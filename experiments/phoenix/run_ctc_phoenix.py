"""PHOENIX BiGRU+CTC training — extracted from train_ctc_phoenix.ipynb"""
from pathlib import Path
import json
import numpy as np
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

FEATURES_DIR = Path('M:/tsl-recognition/experiments/phoenix/features')
MANIFEST     = FEATURES_DIR / 'manifest.json'
ARTIFACTS    = Path('M:/tsl-recognition/experiments/phoenix/artifacts')
ARTIFACTS.mkdir(parents=True, exist_ok=True)

V4B_CKPT = Path('M:/tsl-recognition/experiments/bigru/artifacts/bigru_phase1_v4b.pt')

FEATURE_DIM = 180
SEED        = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

# ── Vocabulary ────────────────────────────────────────────────────────────────
manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
for split, samples in manifest.items():
    print(f'{split}: {len(samples)} samples')

all_train_glosses = [g for s in manifest['train'] for g in s['glosses']]
vocab = sorted(set(all_train_glosses))
print(f'\nVocabulary size: {len(vocab)} glosses')

BLANK     = 0
label2idx = {g: i + 1 for i, g in enumerate(vocab)}
idx2label = {i: g for g, i in label2idx.items()}
NUM_CLASSES = len(vocab)

# ── Data loading ──────────────────────────────────────────────────────────────
def load_split(split_name):
    samples = manifest.get(split_name, [])
    loaded = []
    skipped_oov = skipped_empty = skipped_ctc = 0

    for s in samples:
        npy_path = FEATURES_DIR.parent / s['file']
        if not npy_path.exists():
            skipped_empty += 1
            continue

        glosses = s['glosses']
        if any(g not in label2idx for g in glosses):
            skipped_oov += 1
            continue

        target = [label2idx[g] for g in glosses]
        feats  = np.load(str(npy_path)).astype(np.float32)
        T      = feats.shape[0]
        if T == 0:
            skipped_empty += 1
            continue
        if T < 2 * len(target) - 1:
            skipped_ctc += 1
            continue

        loaded.append((feats, target, s.get('signer', '')))

    print(f'{split_name}: {len(loaded)} usable | OOV={skipped_oov} empty={skipped_empty} ctc_constraint={skipped_ctc}')
    return loaded


train_data = load_split('train')
dev_data   = load_split('dev')
test_data  = load_split('test')

lengths = [d[0].shape[0] for d in train_data]
print(f'\nTrain frame lengths: min={min(lengths)} max={max(lengths)} mean={np.mean(lengths):.0f} median={np.median(lengths):.0f}')

# ── Dataset + DataLoader ──────────────────────────────────────────────────────
MAX_FRAMES = 500

class PhoenixDataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        feats, target, _ = self.data[idx]
        feats = feats[:MAX_FRAMES]
        return torch.tensor(feats), torch.tensor(target, dtype=torch.long)


def collate_fn(batch):
    seqs, targets = zip(*batch)
    input_lengths  = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    max_T = input_lengths.max().item()
    padded = torch.zeros(len(seqs), max_T, FEATURE_DIM)
    for i, s in enumerate(seqs):
        padded[i, :s.shape[0]] = s
    targets_cat = torch.cat(targets)
    return padded, targets_cat, input_lengths, target_lengths


BATCH        = 16
train_loader = DataLoader(PhoenixDataset(train_data), batch_size=BATCH, shuffle=True,  collate_fn=collate_fn, num_workers=0)
dev_loader   = DataLoader(PhoenixDataset(dev_data),   batch_size=BATCH, shuffle=False, collate_fn=collate_fn, num_workers=0)
print(f'Train batches: {len(train_loader)}  Dev batches: {len(dev_loader)}')

# ── Model ─────────────────────────────────────────────────────────────────────
class BiGRUCTC(nn.Module):
    def __init__(self, input_dim=180, hidden=256, layers=2, num_classes=None, dropout=0.4):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden, num_layers=layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.ctc_head = nn.Linear(hidden * 2, num_classes + 1)

    def forward(self, x):
        out, _ = self.gru(x)
        logits  = self.ctc_head(out)
        return logits.permute(1, 0, 2)


model = BiGRUCTC(input_dim=FEATURE_DIM, num_classes=NUM_CLASSES).to(device)

if V4B_CKPT.exists():
    v4b_state   = torch.load(str(V4B_CKPT), map_location=device)
    gru_weights = {k[len('gru.'):]: v for k, v in v4b_state.items() if k.startswith('gru.')}
    try:
        model.gru.load_state_dict(gru_weights, strict=True)
        print('GRU weights loaded from v4b (warm start)')
    except RuntimeError as e:
        print(f'GRU weight mismatch, training from scratch: {e}')
else:
    print('v4b checkpoint not found — training from scratch')

total_params = sum(p.numel() for p in model.parameters())
print(f'Total params: {total_params:,}  |  Vocab: {NUM_CLASSES} + blank')

# ── Training loop ─────────────────────────────────────────────────────────────
EPOCHS   = 80
LR       = 1e-3
PATIENCE = 15
CTC_CKPT = ARTIFACTS / 'bigru_ctc_phoenix_v1.pt'

criterion = nn.CTCLoss(blank=BLANK, reduction='mean', zero_infinity=True)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

best_val_loss    = float('inf')
patience_counter = 0
history          = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for x, tgt, in_lens, tgt_lens in train_loader:
        x, tgt     = x.to(device), tgt.to(device)
        in_lens, tgt_lens = in_lens.to(device), tgt_lens.to(device)
        optimizer.zero_grad()
        log_probs = model(x).log_softmax(2)
        loss = criterion(log_probs, tgt, in_lens, tgt_lens)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for x, tgt, in_lens, tgt_lens in dev_loader:
            x, tgt     = x.to(device), tgt.to(device)
            in_lens, tgt_lens = in_lens.to(device), tgt_lens.to(device)
            log_probs = model(x).log_softmax(2)
            val_loss += criterion(log_probs, tgt, in_lens, tgt_lens).item()
    val_loss /= len(dev_loader)
    scheduler.step(val_loss)

    history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})
    print(f'Epoch {epoch:03d} | train={train_loss:.4f} val={val_loss:.4f}')

    if val_loss < best_val_loss:
        best_val_loss    = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), str(CTC_CKPT))
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f'Early stop at epoch {epoch}')
            break

print(f'\nBest val loss: {best_val_loss:.4f}  |  Checkpoint: {CTC_CKPT}')

# Save history
(ARTIFACTS / 'training_history_phoenix_v1.json').write_text(
    json.dumps(history, indent=2), encoding='utf-8'
)

# ── WER evaluation ────────────────────────────────────────────────────────────
def greedy_decode(log_probs_TNC, input_lengths):
    preds = log_probs_TNC.argmax(2).permute(1, 0)
    results = []
    for i, pred in enumerate(preds):
        pred = pred[:input_lengths[i]].tolist()
        decoded = []
        prev = None
        for p in pred:
            if p != prev:
                if p != BLANK:
                    decoded.append(p)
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
            d[i][j] = d[i-1][j-1] if r[i-1] == h[j-1] else min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+1)
    return d[len(r)][len(h)] / max(len(r), 1)


model.load_state_dict(torch.load(str(CTC_CKPT), map_location=device))
model.eval()

all_wer = []
n_exact = 0
examples = []

with torch.no_grad():
    for x, tgt_flat, in_lens, tgt_lens in dev_loader:
        x = x.to(device)
        log_probs = model(x).log_softmax(2)
        decoded   = greedy_decode(log_probs.cpu(), in_lens)
        offset = 0
        for i, tl in enumerate(tgt_lens.tolist()):
            ref = tgt_flat[offset:offset + tl].tolist()
            hyp = decoded[i]
            wer = word_error_rate(ref, hyp)
            all_wer.append(wer)
            if ref == hyp:
                n_exact += 1
            if len(examples) < 10:
                examples.append((
                    [idx2label.get(r, '?') for r in ref],
                    [idx2label.get(h, '?') for h in hyp],
                    wer,
                ))
            offset += tl

mean_wer    = np.mean(all_wer)
exact_match = n_exact / len(all_wer)

print(f'\nDev WER:      {mean_wer*100:.1f}%')
print(f'Exact match:  {exact_match*100:.1f}%  ({n_exact}/{len(all_wer)})')
print()
print('Sample decodes:')
for ref, hyp, wer in examples:
    status = 'OK' if ref == hyp else 'ERR'
    print(f'  [{status}] REF: {" ".join(ref)}')
    print(f'        HYP: {" ".join(hyp) if hyp else "<empty>"}  (WER={wer:.2f})')

# ── Final summary ─────────────────────────────────────────────────────────────
print()
print('=' * 60)
print('PHOENIX BiGRU+CTC Feasibility Result')
print('=' * 60)
print(f'Architecture : BiGRU (hidden=256, layers=2, bidirectional) + CTC')
print(f'Init         : GRU from TSL Phase 1 v4b (warm start)')
print(f'Vocab        : {NUM_CLASSES} DGS glosses')
print(f'Train samples: {len(train_data)}')
print(f'Dev samples  : {len(dev_data)}')
print(f'Best val loss: {best_val_loss:.4f}')
print(f'Dev WER      : {mean_wer*100:.1f}%')
print(f'Exact match  : {exact_match*100:.1f}%')
print()
print('Literature skeleton-based SOTA on PHOENIX: ~25-35% WER')
print('Gap explanation: no optical flow, no ensemble, single-stream skeleton only')
print()
verdict = 'PASS' if mean_wer < 0.60 else 'FAIL'
print(f'Verdict: {verdict}')
if verdict == 'PASS':
    print('Conclusion: BiGRU+CTC pipeline learns from real continuous SLR data.')
    print('The same architecture is viable for TSL given equivalent dataset collection.')

# Save final results
results = {
    'dev_wer': float(mean_wer),
    'exact_match': float(exact_match),
    'best_val_loss': float(best_val_loss),
    'num_classes': NUM_CLASSES,
    'train_samples': len(train_data),
    'dev_samples': len(dev_data),
    'verdict': verdict,
}
(ARTIFACTS / 'results_phoenix_v1.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
print(f'\nResults saved to {ARTIFACTS / "results_phoenix_v1.json"}')
