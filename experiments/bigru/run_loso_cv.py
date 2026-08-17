"""
Leave-One-Signer-Out Cross-Validation (LOSO-CV)
================================================
For each signer in the dataset, trains a fresh BiGRU on all OTHER signers
and evaluates on the held-out signer.

Usage:
    py -3.11 experiments/bigru/run_loso_cv.py
    py -3.11 experiments/bigru/run_loso_cv.py --signer C15        # single signer
    py -3.11 experiments/bigru/run_loso_cv.py --overwrite          # re-run all

Output:
    experiments/bigru/artifacts/loso_cv/signer_C01.json  (one per signer)
    experiments/bigru/artifacts/loso_cv/summary.json      (written when all done)

Resume: existing signer JSON files are skipped unless --overwrite is set.
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# ── Paths ────────────────────────────────────────────────────────────────────
FEATURES_DIR = Path(__file__).parent.parent / "tsl_dataset" / "features"
OUT_DIR      = Path(__file__).parent / "artifacts" / "loso_cv"

# ── Hyperparams (same as crosssigner_holdout_test.ipynb) ────────────────────
MAX_LEN   = 120
FEAT_DIM  = 180
HIDDEN    = 256
LAYERS    = 2
DROPOUT   = 0.3
BATCH     = 64
EPOCHS    = 200
LR        = 1e-3
PATIENCE  = 15
VAL_FRAC  = 0.10


# ── Data loading ─────────────────────────────────────────────────────────────
def load_all_features(features_dir: Path):
    labels    = sorted(d.name for d in features_dir.iterdir() if d.is_dir())
    label2idx = {l: i for i, l in enumerate(labels)}

    X, y, source_ids, signer_ids, seq_lengths = [], [], [], [], []

    for label in labels:
        for npy in sorted((features_dir / label).glob("*.npy")):
            stem = npy.stem
            for suffix in ("_x075", "_x085", "_x10"):
                if stem.endswith(suffix):
                    source_id = stem[: -len(suffix)]
                    break
            else:
                source_id = stem

            m = re.search(r"C(\d+)", source_id)
            signer = f"C{m.group(1)}" if m else "unknown"

            seq = np.load(str(npy)).astype(np.float32)
            T = seq.shape[0]
            real_len = min(T, MAX_LEN)

            if T >= MAX_LEN:
                seq = seq[:MAX_LEN]
            else:
                pad = np.zeros((MAX_LEN - T, FEAT_DIM), dtype=np.float32)
                seq = np.concatenate([seq, pad], axis=0)

            X.append(seq)
            y.append(label2idx[label])
            source_ids.append(f"{label}/{source_id}")
            signer_ids.append(signer)
            seq_lengths.append(real_len)

    return (
        np.stack(X),
        np.array(y),
        np.array(source_ids),
        np.array(signer_ids),
        np.array(seq_lengths, dtype=np.int32),
        labels,
    )


# ── Dataset ──────────────────────────────────────────────────────────────────
class SignDataset(Dataset):
    def __init__(self, X, y, lengths, augment=False):
        self.X, self.y, self.lengths, self.augment = X, y, lengths, augment

    def __len__(self):
        return len(self.X)

    def _time_stretch(self, x, real_len):
        rate      = np.random.uniform(0.85, 1.15)
        new_T     = max(1, int(real_len * rate))
        real_part = x[:real_len]
        old_idx   = np.arange(real_len, dtype=np.float32)
        new_idx   = np.linspace(0, real_len - 1, new_T)
        stretched = np.zeros((new_T, x.shape[1]), dtype=np.float32)
        for d in range(x.shape[1]):
            stretched[:, d] = np.interp(new_idx, old_idx, real_part[:, d])
        result   = np.zeros_like(x)
        copy_len = min(new_T, x.shape[0])
        result[:copy_len] = stretched[:copy_len]
        return result, min(new_T, x.shape[0])

    def __getitem__(self, idx):
        x, real_len = self.X[idx].copy(), int(self.lengths[idx])
        if self.augment:
            x, real_len = self._time_stretch(x, real_len)
            x[:real_len] += np.random.randn(real_len, x.shape[1]).astype(np.float32) * 0.01
        return (
            torch.tensor(x),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(real_len, dtype=torch.long),
        )


# ── Model ────────────────────────────────────────────────────────────────────
class BiGRUAttn(nn.Module):
    def __init__(self, input_dim, hidden, layers, num_classes, dropout):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.attn       = nn.Linear(hidden * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, lengths=None):
        out, _ = self.gru(x)
        scores = self.attn(out).squeeze(-1)
        if lengths is not None:
            mask   = torch.arange(x.size(1), device=x.device)[None, :] >= lengths[:, None]
            scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        context = (weights * out).sum(dim=1)
        return self.classifier(context)


# ── Single LOSO round ─────────────────────────────────────────────────────────
def run_one_signer(
    holdout: str,
    X, y, source_ids, signer_ids, seq_lengths, labels,
    device, out_dir: Path,
) -> dict:
    np.random.seed(42)
    torch.manual_seed(42)

    test_mask  = signer_ids == holdout
    other_idx  = np.where(~test_mask)[0].tolist()
    test_idx   = np.where(test_mask)[0].tolist()

    if not test_idx:
        return None

    # Source-based val split
    source_to_idx = defaultdict(list)
    for i in other_idx:
        source_to_idx[source_ids[i]].append(i)

    train_idx, val_idx = [], []
    for label in labels:
        srcs = sorted(s for s in source_to_idx if s.startswith(label + "/"))
        np.random.shuffle(srcs)
        n_val = max(1, round(len(srcs) * VAL_FRAC))
        for s in srcs[:n_val]:  val_idx.extend(source_to_idx[s])
        for s in srcs[n_val:]: train_idx.extend(source_to_idx[s])

    train_ds = SignDataset(X[train_idx], y[train_idx], seq_lengths[train_idx], augment=True)
    val_ds   = SignDataset(X[val_idx],   y[val_idx],   seq_lengths[val_idx],   augment=False)
    test_ds  = SignDataset(X[test_idx],  y[test_idx],  seq_lengths[test_idx],  augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH)

    model     = BiGRUAttn(FEAT_DIM, HIDDEN, LAYERS, len(labels), DROPOUT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=4, factor=0.5)
    criterion = nn.CrossEntropyLoss()

    best_val, patience_ctr, best_state = 0.0, 0, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb, lb in train_loader:
            xb, yb, lb = xb.to(device), yb.to(device), lb.to(device)
            optimizer.zero_grad()
            criterion(model(xb, lb), yb).backward()
            optimizer.step()

        model.eval()
        vcorr = vtot = 0
        with torch.no_grad():
            for xb, yb, lb in val_loader:
                vcorr += (model(xb.to(device), lb.to(device)).argmax(1) == yb.to(device)).sum().item()
                vtot  += len(yb)
        val_acc = vcorr / vtot
        scheduler.step(1 - val_acc)

        if val_acc > best_val:
            best_val     = val_acc
            patience_ctr = 0
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                break

    # Evaluate on held-out signer
    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, yb, lb in test_loader:
            preds = model(xb.to(device), lb.to(device)).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(yb.numpy())

    all_preds = np.array(all_preds)
    all_true  = np.array(all_true)
    accuracy  = float((all_preds == all_true).mean())

    per_word = {}
    for i, lbl in enumerate(labels):
        mask = all_true == i
        if mask.sum() > 0:
            per_word[lbl] = {
                "acc":   float((all_preds[mask] == i).mean()),
                "n":     int(mask.sum()),
                "correct": int((all_preds[mask] == i).sum()),
            }

    return {
        "signer":        holdout,
        "accuracy":      accuracy,
        "n_test":        len(test_idx),
        "n_words":       len(per_word),
        "best_val_acc":  float(best_val),
        "epochs_run":    epoch,
        "per_word":      per_word,
    }


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser()
    parser.add_argument("--signer",    nargs="+", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Output : {OUT_DIR}")
    print()

    print("Loading features...", flush=True)
    t0 = time.time()
    X, y, source_ids, signer_ids, seq_lengths, labels = load_all_features(FEATURES_DIR)
    print(f"  {len(X)} samples, {len(labels)} labels, loaded in {time.time()-t0:.1f}s")

    all_signers = sorted(set(signer_ids), key=lambda s: int(re.search(r"\d+", s).group()))
    signers     = args.signer if args.signer else all_signers
    invalid     = [s for s in signers if s not in set(signer_ids)]
    if invalid:
        print(f"ERROR: unknown signer(s): {invalid}")
        sys.exit(1)

    print(f"Signers: {len(signers)} / {len(all_signers)} total")
    print()

    wall_start = time.time()
    for i, signer in enumerate(signers, 1):
        out_file = OUT_DIR / f"signer_{signer}.json"
        if out_file.exists() and not args.overwrite:
            print(f"[{i:02d}/{len(signers)}] {signer}  SKIP (already done)")
            continue

        t1 = time.time()
        print(f"[{i:02d}/{len(signers)}] {signer} ...", end=" ", flush=True)

        result = run_one_signer(
            signer, X, y, source_ids, signer_ids, seq_lengths, labels, device, OUT_DIR
        )
        if result is None:
            print("SKIP (no test samples)")
            continue

        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        elapsed = time.time() - t1
        done    = i
        eta     = (len(signers) - done) * (time.time() - wall_start) / done
        print(
            f"acc={result['accuracy']:.3f}  n={result['n_test']:>3}  "
            f"words={result['n_words']:>2}  {elapsed:.0f}s  ETA {eta/60:.0f}m"
        )

    # Write summary
    all_results = []
    for signer in all_signers:
        f = OUT_DIR / f"signer_{signer}.json"
        if f.exists():
            all_results.append(json.loads(f.read_text(encoding="utf-8")))

    if all_results:
        accs    = [r["accuracy"] for r in all_results]
        summary = {
            "n_signers":    len(all_results),
            "mean_acc":     float(np.mean(accs)),
            "std_acc":      float(np.std(accs)),
            "min_acc":      float(np.min(accs)),
            "max_acc":      float(np.max(accs)),
            "per_signer":   {r["signer"]: r["accuracy"] for r in all_results},
        }
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print()
        print(f"LOSO-CV complete: mean={summary['mean_acc']:.3f} ± {summary['std_acc']:.3f}")
        print(f"  Range: [{summary['min_acc']:.3f}, {summary['max_acc']:.3f}]")
        print(f"Summary → {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
