"""
PHOENIX BiGRU+CTC — v2
======================
Changes from v1:
  - Features  : 308-dim (180 skeleton + 64 left-hand CNN + 64 right-hand CNN)
  - Warm start: partial from v4b (skeleton input cols + hidden weights)
  - Train     : speed perturbation + feature noise + mirror augmentation
  - Eval      : greedy CTC  AND  beam search + bigram LM

Run after extract_phoenix_features_v2.py has finished:
    py -3.11 experiments/phoenix/run_ctc_phoenix_v2.py
"""

from pathlib import Path
from collections import Counter, defaultdict
import json
import numpy as np
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ── Paths ─────────────────────────────────────────────────────────────────────
FEATURES_DIR = Path('M:/tsl-recognition/experiments/phoenix/features_v2')
MANIFEST     = FEATURES_DIR / 'manifest_v2.json'
ARTIFACTS    = Path('M:/tsl-recognition/experiments/phoenix/artifacts')
ARTIFACTS.mkdir(parents=True, exist_ok=True)

V4B_CKPT = Path('M:/tsl-recognition/experiments/bigru/artifacts/bigru_phase1_v4b.pt')

# ── Config ────────────────────────────────────────────────────────────────────
FEATURE_DIM    = 308      # 180 skeleton + 64 left CNN + 64 right CNN
SKELETON_DIM   = 180      # dims 0-179 come from v1 skeleton
HOLDOUT_SIGNER = 'Signer01'

SEED      = 42
BATCH     = 16
MAX_FRAMES = 500
EPOCHS    = 200
LR        = 3e-4
PATIENCE  = 15

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)
print('Feature dim:', FEATURE_DIM)

# ── Vocabulary + cross-signer split ──────────────────────────────────────────
manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
for split, samples in manifest.items():
    print(f'{split}: {len(samples)} samples')

all_train_glosses = [g for s in manifest['train'] for g in s['glosses']]
vocab = sorted(set(all_train_glosses))
print(f'\nVocabulary: {len(vocab)} glosses')

BLANK     = 0
label2idx = {g: i + 1 for i, g in enumerate(vocab)}
idx2label = {i: g for g, i in label2idx.items()}
NUM_CLASSES = len(vocab)

manifest['cross_signer'] = [s for s in manifest['train'] if s['signer'] == HOLDOUT_SIGNER]
manifest['train']        = [s for s in manifest['train'] if s['signer'] != HOLDOUT_SIGNER]
print(f'Cross-signer holdout: {HOLDOUT_SIGNER} ({len(manifest["cross_signer"])} samples)')

# ── Data loading ──────────────────────────────────────────────────────────────
def load_split(split_name):
    loaded = []
    skipped_oov = skipped_empty = skipped_ctc = 0
    for s in manifest.get(split_name, []):
        npy_path = Path(s['file'])
        if not npy_path.exists():
            skipped_empty += 1; continue
        glosses = s['glosses']
        if any(g not in label2idx for g in glosses):
            skipped_oov += 1; continue
        target = [label2idx[g] for g in glosses]
        feats  = np.load(str(npy_path)).astype(np.float32)
        T = feats.shape[0]
        if T == 0:
            skipped_empty += 1; continue
        if T < 2 * len(target) - 1:
            skipped_ctc += 1; continue
        loaded.append((feats, target, s.get('signer', '')))
    print(f'{split_name}: {len(loaded)} usable | OOV={skipped_oov} empty={skipped_empty} ctc={skipped_ctc}')
    return loaded

train_data        = load_split('train')
dev_data          = load_split('dev')
cross_signer_data = load_split('cross_signer')

# ── Data augmentation ─────────────────────────────────────────────────────────
def speed_perturb(feats, lo=0.8, hi=1.2):
    """Randomly stretch or compress the temporal axis."""
    T = feats.shape[0]
    rate = np.random.uniform(lo, hi)
    new_T = max(4, int(T * rate))
    old_t = np.linspace(0, T - 1, T)
    new_t = np.linspace(0, T - 1, new_T)
    out = np.empty((new_T, feats.shape[1]), dtype=feats.dtype)
    for d in range(feats.shape[1]):
        out[:, d] = np.interp(new_t, old_t, feats[:, d])
    return out


def add_noise(feats, sigma=0.01):
    return feats + np.random.randn(*feats.shape).astype(np.float32) * sigma


def mirror_hands(feats):
    """Swap left ↔ right hand dims (skeleton cols 0-41 ↔ 42-83, CNN cols 180-243 ↔ 244-307)."""
    f = feats.copy()
    f[:, 0:42],   f[:, 42:84]   = feats[:, 42:84].copy(),   feats[:, 0:42].copy()
    f[:, 180:244], f[:, 244:308] = feats[:, 244:308].copy(), feats[:, 180:244].copy()
    # Negate x-coords of skeleton hand landmarks (even indices within each 42-dim block)
    for start in (0, 42):
        f[:, start:start+42:2] *= -1
    return f


def augment(feats):
    if random.random() < 0.5:
        feats = speed_perturb(feats)
    if random.random() < 0.5:
        feats = add_noise(feats)
    if random.random() < 0.3:
        feats = mirror_hands(feats)
    return feats


# ── Dataset + DataLoader ──────────────────────────────────────────────────────
class PhoenixDataset(Dataset):
    def __init__(self, data, training=False):
        self.data     = data
        self.training = training

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        feats, target, _ = self.data[idx]
        if self.training:
            feats = augment(feats)
        feats = feats[:MAX_FRAMES]
        return torch.tensor(feats), torch.tensor(target, dtype=torch.long)


def collate_fn(batch):
    seqs, targets   = zip(*batch)
    input_lengths   = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    target_lengths  = torch.tensor([len(t) for t in targets], dtype=torch.long)
    max_T  = input_lengths.max().item()
    padded = torch.zeros(len(seqs), max_T, FEATURE_DIM)
    for i, s in enumerate(seqs):
        padded[i, :s.shape[0]] = s
    return padded, torch.cat(targets), input_lengths, target_lengths


train_loader = DataLoader(PhoenixDataset(train_data, training=True),
                          batch_size=BATCH, shuffle=True, collate_fn=collate_fn, num_workers=0)
dev_loader   = DataLoader(PhoenixDataset(dev_data),
                          batch_size=BATCH, shuffle=False, collate_fn=collate_fn, num_workers=0)
cs_loader    = DataLoader(PhoenixDataset(cross_signer_data),
                          batch_size=BATCH, shuffle=False, collate_fn=collate_fn, num_workers=0)

print(f'Train batches: {len(train_loader)}  Dev batches: {len(dev_loader)}')

# ── Model ─────────────────────────────────────────────────────────────────────
class BiGRUCTC(nn.Module):
    def __init__(self, input_dim=FEATURE_DIM, hidden=256, layers=2,
                 num_classes=None, dropout=0.5):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.ctc_head = nn.Linear(hidden * 2, num_classes + 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.ctc_head(out).permute(1, 0, 2)   # (T, N, C+1)


model = BiGRUCTC(num_classes=NUM_CLASSES).to(device)

# Partial warm start from v4b:
#   - weight_ih (input→hidden): copy skeleton cols [0:180], keep random for CNN cols [180:308]
#   - weight_hh (hidden→hidden): same shape → copy directly
#   - biases: same shape → copy directly
if V4B_CKPT.exists():
    v4b     = torch.load(str(V4B_CKPT), map_location=device)
    state   = model.state_dict()
    n_copied = 0
    for key, val in v4b.items():
        if not key.startswith('gru.'):
            continue
        if key not in state:
            continue
        if 'weight_ih' in key:
            new_w = state[key].clone()
            new_w[:, :SKELETON_DIM] = val        # skeleton dims from v4b
            state[key] = new_w                   # CNN dims keep random init
        elif state[key].shape == val.shape:
            state[key] = val
        n_copied += 1
    model.load_state_dict(state)
    print(f'Partial warm start: {n_copied} tensors from v4b (skeleton cols + hidden weights)')
else:
    print('v4b not found — training from scratch')

print(f'Params: {sum(p.numel() for p in model.parameters()):,}  '
      f'Input: {FEATURE_DIM}-dim  Vocab: {NUM_CLASSES}+blank')

# ── Training ──────────────────────────────────────────────────────────────────
CKPT      = ARTIFACTS / 'bigru_ctc_phoenix_v2.pt'
criterion = nn.CTCLoss(blank=BLANK, reduction='mean', zero_infinity=True)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

best_val  = float('inf')
no_impr   = 0
history   = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for x, tgt, in_lens, tgt_lens in train_loader:
        x, tgt           = x.to(device), tgt.to(device)
        in_lens, tgt_lens = in_lens.to(device), tgt_lens.to(device)
        optimizer.zero_grad()
        lp = model(x).log_softmax(2)
        loss = criterion(lp, tgt, in_lens, tgt_lens)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x, tgt, in_lens, tgt_lens in dev_loader:
            x, tgt           = x.to(device), tgt.to(device)
            in_lens, tgt_lens = in_lens.to(device), tgt_lens.to(device)
            lp = model(x).log_softmax(2)
            val_loss += criterion(lp, tgt, in_lens, tgt_lens).item()
    val_loss /= len(dev_loader)
    scheduler.step(val_loss)

    history.append({'epoch': epoch, 'train': train_loss, 'val': val_loss})
    print(f'Epoch {epoch:03d} | train={train_loss:.4f} val={val_loss:.4f}')

    if val_loss < best_val:
        best_val = val_loss
        no_impr  = 0
        torch.save(model.state_dict(), str(CKPT))
    else:
        no_impr += 1
        if no_impr >= PATIENCE:
            print(f'Early stop at epoch {epoch}')
            break

print(f'\nBest val loss: {best_val:.4f}  Checkpoint: {CKPT}')
(ARTIFACTS / 'training_history_phoenix_v2.json').write_text(
    json.dumps(history, indent=2), encoding='utf-8')

# ── Greedy decode helper ──────────────────────────────────────────────────────
def greedy_decode(log_probs_TNC, input_lengths):
    preds = log_probs_TNC.argmax(2).permute(1, 0)
    results = []
    for i, pred in enumerate(preds):
        pred    = pred[:input_lengths[i]].tolist()
        decoded, prev = [], None
        for p in pred:
            if p != prev:
                if p != BLANK: decoded.append(p)
                prev = p
        results.append(decoded)
    return results


def word_error_rate(ref, hyp):
    r, h = ref, hyp
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    for i in range(len(r) + 1): d[i][0] = i
    for j in range(len(h) + 1): d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = d[i-1][j-1] if r[i-1] == h[j-1] else \
                      min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+1)
    return d[len(r)][len(h)] / max(len(r), 1)


# ── Bigram LM ─────────────────────────────────────────────────────────────────
def build_bigram_lm(data, smoothing=1.0):
    """Count bigrams from training targets; return log-prob dict + default log-prob."""
    unigrams = Counter()
    bigrams  = Counter()
    for _, target, _ in data:
        for g in target:
            unigrams[g] += 1
        for a, b in zip(target, target[1:]):
            bigrams[(a, b)] += 1
    V = len(unigrams)
    lm = {
        (a, b): np.log((cnt + smoothing) / (unigrams[a] + smoothing * V))
        for (a, b), cnt in bigrams.items()
    }
    default = float(np.log(smoothing / (1 + smoothing * V)))
    return lm, default


# ── CTC prefix beam search ────────────────────────────────────────────────────
NEG_INF = float('-inf')

def _ladd(a, b):
    return float(np.logaddexp(a, b))


def beam_search_ctc(log_probs_np, beam_width=10, lm=None, lm_default=-10.0,
                    lm_weight=0.4, top_tokens=25):
    """
    log_probs_np : (T, C) numpy, index 0 = blank
    lm           : dict {(prev_idx, cur_idx): log_prob}
    Returns      : best decoded sequence as list of int
    """
    T, C = log_probs_np.shape

    # beams: {prefix_tuple: [log_p_ending_blank, log_p_ending_nonblank]}
    beams = defaultdict(lambda: [NEG_INF, NEG_INF])
    beams[()][0] = 0.0   # empty prefix, prob 1 via blank

    for t in range(T):
        lp = log_probs_np[t]

        # Limit expansion to top-K non-blank tokens + blank
        top_idx = set(np.argpartition(lp, -min(top_tokens, C-1))[-min(top_tokens, C-1):].tolist())
        top_idx.add(BLANK)

        new_beams = defaultdict(lambda: [NEG_INF, NEG_INF])

        for prefix, (p_b, p_nb) in list(beams.items()):
            p_total = _ladd(p_b, p_nb)

            for c in top_idx:
                if c == BLANK:
                    # Blank → same prefix
                    new_beams[prefix][0] = _ladd(new_beams[prefix][0],
                                                  p_total + lp[BLANK])
                else:
                    lm_bonus = lm_weight * (
                        lm.get((prefix[-1], c), lm_default) if (lm and prefix) else 0.0
                    )
                    lp_c = lp[c] + lm_bonus

                    if prefix and c == prefix[-1]:
                        # Same token as last: only blank path extends prefix
                        ext = prefix + (c,)
                        new_beams[ext][1]    = _ladd(new_beams[ext][1],    p_b  + lp_c)
                        # Non-blank path stays on same prefix (CTC collapse)
                        new_beams[prefix][1] = _ladd(new_beams[prefix][1], p_nb + lp[c])
                    else:
                        ext = prefix + (c,)
                        new_beams[ext][1] = _ladd(new_beams[ext][1], p_total + lp_c)

        # Prune to beam_width
        scored = sorted(new_beams.items(),
                        key=lambda x: _ladd(x[1][0], x[1][1]),
                        reverse=True)
        beams = defaultdict(lambda: [NEG_INF, NEG_INF])
        for k, v in scored[:beam_width]:
            beams[k] = v

    if not beams:
        return []
    best = max(beams.items(), key=lambda x: _ladd(x[1][0], x[1][1]))[0]
    return list(best)


# ── Evaluate (greedy + beam) ──────────────────────────────────────────────────
model.load_state_dict(torch.load(str(CKPT), map_location=device))
model.eval()

print('\nBuilding bigram LM from training data...')
lm, lm_default = build_bigram_lm(train_data)
print(f'LM: {len(lm):,} bigram entries')


def evaluate(loader, label='dev', use_beam=False):
    all_wer_greedy = []
    all_wer_beam   = []
    n_exact_g = n_exact_b = 0
    examples = []

    with torch.no_grad():
        for x, tgt_flat, in_lens, tgt_lens in loader:
            x = x.to(device)
            log_probs = model(x).log_softmax(2)      # (T, N, C)
            lp_cpu    = log_probs.cpu()

            decoded_greedy = greedy_decode(lp_cpu, in_lens)

            offset = 0
            for i, tl in enumerate(tgt_lens.tolist()):
                ref = tgt_flat[offset:offset + tl].tolist()
                hyp_g = decoded_greedy[i]

                wer_g = word_error_rate(ref, hyp_g)
                all_wer_greedy.append(wer_g)
                if ref == hyp_g: n_exact_g += 1

                if use_beam:
                    lp_sample = lp_cpu[:in_lens[i], i, :].numpy()  # (T, C)
                    hyp_b     = beam_search_ctc(lp_sample, lm=lm, lm_default=lm_default)
                    wer_b     = word_error_rate(ref, hyp_b)
                    all_wer_beam.append(wer_b)
                    if ref == hyp_b: n_exact_b += 1

                if len(examples) < 5:
                    examples.append((
                        [idx2label.get(r, '?') for r in ref],
                        [idx2label.get(h, '?') for h in hyp_g],
                        wer_g,
                    ))
                offset += tl

    wer_g = float(np.mean(all_wer_greedy))
    print(f'\n[{label}] Greedy WER: {wer_g*100:.1f}%  '
          f'Exact: {n_exact_g}/{len(all_wer_greedy)} ({n_exact_g/len(all_wer_greedy)*100:.1f}%)')

    if use_beam:
        wer_b = float(np.mean(all_wer_beam))
        print(f'[{label}] Beam  WER: {wer_b*100:.1f}%  '
              f'Exact: {n_exact_b}/{len(all_wer_beam)} ({n_exact_b/len(all_wer_beam)*100:.1f}%)')
    else:
        wer_b = None

    if examples:
        print('Sample decodes (greedy):')
        for ref, hyp, w in examples:
            print(f'  REF: {" ".join(ref)}')
            print(f'  HYP: {" ".join(hyp) if hyp else "<empty>"}  (WER={w:.2f})')

    return wer_g, wer_b


print('\n── Dev set (within-signer) ──────────────────────────────────────')
wer_dev_g, wer_dev_b = evaluate(dev_loader, label='dev', use_beam=True)

print('\n── Cross-signer (Signer01) ──────────────────────────────────────')
wer_cs_g, wer_cs_b = evaluate(cs_loader, label='cross', use_beam=True)

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print('=' * 60)
print('PHOENIX BiGRU+CTC v2 — Result Summary')
print('=' * 60)
print(f'Features     : {FEATURE_DIM}-dim (180 skeleton + 64×2 hand CNN)')
print(f'Augmentation : speed + noise + mirror')
print(f'Train samples: {len(train_data)}  |  Vocab: {NUM_CLASSES}')
print(f'Best val loss: {best_val:.4f}')
print()
print(f'{"Metric":<30} {"V1 baseline":>12} {"V2 greedy":>12} {"V2 beam":>12}')
print('-' * 66)
print(f'{"Dev WER (within-signer)":<30} {"60.5%":>12} {wer_dev_g*100:>11.1f}% '
      f'{(wer_dev_b*100 if wer_dev_b else float("nan")):>11.1f}%')
print(f'{"Cross-signer WER":<30} {"73.7%":>12} {wer_cs_g*100:>11.1f}% '
      f'{(wer_cs_b*100 if wer_cs_b else float("nan")):>11.1f}%')

if wer_dev_b is not None:
    gap_g = (wer_cs_g - wer_dev_g) * 100
    gap_b = (wer_cs_b - wer_dev_b) * 100
    print(f'{"Cross-signer gap":<30} {"13.2 pp":>12} {gap_g:>+11.1f}pp {gap_b:>+11.1f}pp')

verdict = 'PASS' if wer_dev_b is not None and wer_dev_b < 0.60 else \
          ('PASS' if wer_dev_g < 0.60 else 'FAIL')
print(f'\nVerdict: {verdict}  (threshold: WER < 60%)')

results = {
    'version': 'v2',
    'feature_dim': FEATURE_DIM,
    'best_val_loss': float(best_val),
    'train_samples': len(train_data),
    'dev_greedy_wer': float(wer_dev_g),
    'dev_beam_wer': float(wer_dev_b) if wer_dev_b is not None else None,
    'cross_greedy_wer': float(wer_cs_g),
    'cross_beam_wer': float(wer_cs_b) if wer_cs_b is not None else None,
    'gap_greedy_pp': float((wer_cs_g - wer_dev_g) * 100),
    'gap_beam_pp': float((wer_cs_b - wer_dev_b) * 100) if wer_cs_b and wer_dev_b else None,
    'verdict': verdict,
    'v1_baseline': {'dev_wer': 0.605, 'cross_wer': 0.737, 'gap_pp': 13.2},
}
(ARTIFACTS / 'results_phoenix_v2.json').write_text(
    json.dumps(results, indent=2), encoding='utf-8')
print(f'\nResults → {ARTIFACTS / "results_phoenix_v2.json"}')
