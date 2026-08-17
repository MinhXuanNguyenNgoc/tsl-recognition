# Code Guide — What to Run and How

This guide covers every runnable script and notebook in the project.
Files are grouped by how long they take, so you know what to kick off
before you leave for the night and what's safe to run during the day.

---

## Quick reference: how long does each file take?

| File | Runtime | When to run |
|------|---------|-------------|
| `experiments/bigru/export_phase1_onnx.py` | ~30 sec | Anytime |
| `codedemo/tools/holistic_live_dev_server.py` | instant (server) | Anytime |
| `experiments/bigru/crosssigner_holdout_test.ipynb` | ~2 min | Anytime |
| `experiments/bigru/loso_cv_analysis.ipynb` | ~1 min | After LOSO-CV completes |
| `experiments/bigru/feature_analysis_knn_tsne.ipynb` | ~5 min | Anytime |
| `experiments/bigru/train_bigru_v4b_local.ipynb` | ~15 min | Anytime (GPU) |
| `experiments/bigru/train_ctc_v1_local.ipynb` | ~20 min | Anytime (GPU) |
| `experiments/conformer/train_ctc_conformer.ipynb` | ~45 min | Anytime (GPU) |
| `experiments/phoenix/train_ctc_phoenix.ipynb` | ~1.5 h | Daytime |
| `experiments/tsl_dataset/build_features.py` | ~2 h | **Run overnight** |
| `experiments/tsl_dataset/collect_clips.py` | ~3 h | **Run overnight** |
| `experiments/tsl_dataset/build_features_rtmw.py` | ~4 h | **Run overnight (GPU)** |
| `experiments/bigru/run_loso_cv.py` | ~137 h total | **Run over several nights** |

---

## Overnight / Long-Running Jobs

These take too long to babysit. Start them before you leave, check in the morning.

---

### `experiments/bigru/run_loso_cv.py` — ⏱ ~137 hours total

**What it does:**
Leave-One-Signer-Out Cross-Validation. Trains one fresh BiGRU model per signer
(403 signers total), each time holding that signer out of training and measuring
accuracy on their clips alone. This is the experiment that will reveal WHY the
cross-signer gap exists — whether it is a few outlier signers or a uniform problem.

**Status:** 1 signer done (G1C1, accuracy 64.7%). The script auto-skips finished signers.

**How to run:**
```powershell
# From repo root — picks up where it left off automatically
py -3.11 experiments\bigru\run_loso_cv.py
```

**Useful options:**
```powershell
# Run only one specific signer (quick test that the script works)
py -3.11 experiments\bigru\run_loso_cv.py --signer C15

# Re-run a signer even if result file already exists
py -3.11 experiments\bigru\run_loso_cv.py --signer G1C2 --overwrite
```

**Output:** One JSON per signer in `experiments/bigru/artifacts/loso_cv/signer_XXX.json`,
plus a `summary.json` when all folds complete.

**What to do with the output:** Once all 403 files exist, open
`experiments/bigru/loso_cv_analysis.ipynb` and run all cells. It produces a
per-signer accuracy chart and a diagnosis of whether the gap is uniform or concentrated.

**To run in background (Windows):**
```powershell
Start-Process powershell -ArgumentList "-Command py -3.11 experiments\bigru\run_loso_cv.py" -WindowStyle Minimized
```

---

### `experiments/tsl_dataset/collect_clips.py` — ⏱ ~2–3 hours

**What it does:**
Downloads all TSL corpus videos (via the government API) and cuts out one clip per
word occurrence using FFmpeg. Applies speed augmentation at 0.75×, 0.85×, and 1.0×.
Only needed if `experiments/tsl_dataset/clips/` does not exist (it is not in git
because the folder is ~12 GB).

**How to run:**
```powershell
py -3.11 experiments\tsl_dataset\collect_clips.py --uuid-file experiments\tsl_dataset\uuids.txt
```

**Output:** `experiments/tsl_dataset/clips/LABEL/signer_clipnumber_speed.mp4`

**Note:** The script is resumable — it skips clips that already exist on disk.
If it gets interrupted, just re-run the same command.

---

### `experiments/tsl_dataset/build_features.py` — ⏱ ~2 hours

**What it does:**
Runs MediaPipe Holistic on every clip in `clips/` and saves the 180-dimensional
skeleton feature sequence as a `.npy` file in `features/`. Only needed if
`features/` does not exist — it is included in git as `features.zip`, so unzip
first before checking if you need to re-run this.

```powershell
# Check first — only regenerate if features/ is missing
Expand-Archive experiments\tsl_dataset\features.zip experiments\tsl_dataset\
```

**How to run (if features.zip is gone or you want to re-extract):**
```powershell
py -3.11 experiments\tsl_dataset\build_features.py
```

**Output:** `experiments/tsl_dataset/features/LABEL/clipname.npy`

---

### `experiments/tsl_dataset/build_features_rtmw.py` — ⏱ ~4 hours (needs GPU)

**What it does:**
Same as `build_features.py` but uses the RTMW whole-body pose estimator instead
of MediaPipe. Used only for the ablation study comparing RTMW vs MediaPipe.

**Result of that ablation:** RTMW was 5.6pp worse than MediaPipe cross-signer.
You probably do not need to re-run this.

**How to run (if you want to repeat the ablation):**
```powershell
pip install onnxruntime-gpu==1.19.2    # one-time setup
py -3.11 experiments\tsl_dataset\build_features_rtmw.py
```

**Output:** `experiments/tsl_dataset/features_rtmw/LABEL/clipname.npy`

---

## Medium Jobs — Run During the Day (30 min – 2 hours)

These are fast enough to run while you do other things but long enough to
not want to run twice by accident.

---

### `experiments/phoenix/train_ctc_phoenix.ipynb` — ⏱ ~1.5 hours

**What it does:**
Trains a BiGRU + CTC model on the RWTH-PHOENIX-Weather 2014 German Sign Language
corpus. This is a proxy experiment for continuous sentence recognition — it tells
you how well the architecture scales to real multi-word sentences before you have
TSL sentence data.

**Result from last run:** Dev WER 65.1%, cross-signer WER 73.7%.

**How to run:** Open in Jupyter or VS Code and run all cells.

**Prerequisites:**
- PHOENIX features must exist at `experiments/phoenix/features/`
- If missing: run `py -3.11 experiments/phoenix/extract_phoenix_features.py`
  (takes ~30 min separately)

---

### `experiments/conformer/train_ctc_conformer.ipynb` — ⏱ ~45 minutes

**What it does:**
Trains a Conformer + CTC model on PHOENIX. The Conformer is a better architecture
than plain BiGRU for sentence-level recognition: it uses both local CNN layers
(catching hand motion between adjacent frames) and global Transformer attention
(catching long-range signing patterns).

**Result from last run:** Dev WER 54.7%, cross-signer WER 66.5%. This is the
best CSLR result in the project.

**How to run:** Open in Jupyter or VS Code and run all cells.

**This is the architecture to use for Phase 2** (real TSL sentence data, when collected).

---

## Short Jobs — Anytime (under 20 minutes)

---

### `experiments/bigru/train_bigru_v4b_local.ipynb` — ⏱ ~15 minutes

**What it does:**
Trains the best isolated-word BiGRU model from scratch on the 45-word TSL dataset.
Architecture: BiGRU (hidden=256, 2 layers, bidirectional) + temporal attention +
classifier head. Achieves **66.4% test accuracy**.

**How to run:** Open in Jupyter or VS Code and run all cells.

**Prerequisites:** `experiments/tsl_dataset/features/` must exist (unzip
`features.zip` if the folder is missing).

**Output:** `experiments/bigru/artifacts/bigru_phase1_v4b.pt`

---

### `experiments/bigru/train_ctc_v1_local.ipynb` — ⏱ ~20 minutes

**What it does:**
Attaches a CTC head to the BiGRU encoder and trains on pseudo-sentences built
by concatenating clips of the 18 best-generalizing words. Tests whether CTC can
work without frame-level annotations.

**Result:** Validation WER 45.6%, exact match 8.5%. Confirms CTC is viable.

**How to run:** Open in Jupyter or VS Code and run all cells.

---

### `experiments/bigru/crosssigner_holdout_test.ipynb` — ⏱ ~2 minutes

**What it does:**
Loads the trained `bigru_phase1_v4b.pt` model and evaluates it on signer C15's
clips (which were never seen during training). Produces per-word cross-signer
accuracy. This is the main evaluation for real-world readiness.

**Result:** 54.1% cross-signer accuracy. Per-word breakdown saved to
`experiments/bigru/artifacts/results_crosssigner_holdout.json`.

**How to run:** Open in Jupyter or VS Code and run all cells.

---

### `experiments/bigru/export_phase1_onnx.py` — ⏱ ~30 seconds

**What it does:**
Exports the trained PyTorch model to ONNX format so the demo backend can run it
without a PyTorch installation. Input: (1, 120, 180) float32. Output: (1, 45) logits.

**How to run:**
```powershell
py -3.11 experiments\bigru\export_phase1_onnx.py
# Output: experiments/bigru/artifacts/bigru_phase1_v4b.onnx
```

**Only re-run if you retrain the model.** The `.onnx` is already committed.

---

### `experiments/bigru/feature_analysis_knn_tsne.ipynb` — ⏱ ~5 minutes

**What it does:**
Two analyses on the feature space:
1. **kNN classifier** using the mean of each clip's frames as input (no temporal
   info). Achieves 39.5% — shows the BiGRU's temporal modeling contributes ~27pp.
2. **t-SNE visualization** colored by word label and by signer — shows whether
   the feature clusters by meaning (good) or by signer identity (bad, would mean
   overfitting to signing style).

**How to run:** Open in Jupyter or VS Code and run all cells.

---

### `experiments/bigru/loso_cv_analysis.ipynb` — ⏱ ~1 minute

**What it does:**
Reads all `signer_XXX.json` files from `artifacts/loso_cv/`, plots per-signer
accuracy, identifies outlier signers, and writes a diagnosis file.

**Only run after LOSO-CV has finished** (all 403 signer JSON files exist).

**How to run:** Open in Jupyter or VS Code and run all cells.

---

## Demo Server

### `codedemo/tools/holistic_live_dev_server.py` — runs until you stop it

**What it does:**
Starts a local web server at `http://localhost:8000/web/holistic-live/` that
serves the real-time TSL recognition demo. The webcam runs MediaPipe Holistic
in the browser (WebAssembly), streams skeleton features to the Python backend,
and displays the predicted word on screen.

**How to run (stub mode — no model needed, returns fake predictions):**
```powershell
cd M:\tsl-recognition\codedemo
.venv\Scripts\activate
py -3.11 tools\holistic_live_dev_server.py
```

**How to run with the real model:**
```powershell
cd M:\tsl-recognition\codedemo
.venv\Scripts\activate
$env:HOLISTIC_RECOGNIZER_MODE = "model"
$env:HOLISTIC_MODEL_PATH      = "M:\tsl-recognition\experiments\bigru\artifacts\bigru_phase1_v4b.onnx"
$env:HOLISTIC_LABELS_PATH     = "M:\tsl-recognition\experiments\bigru\artifacts\labels_phase1.json"
py -3.11 tools\holistic_live_dev_server.py
```

Open: http://localhost:8000/web/holistic-live/

Stop with `Ctrl+C`.

---

## Order to Run (if setting up from scratch)

If you are on a fresh machine with just the repo cloned:

```
Step 1 — unzip features (fast, already done)
  Expand-Archive experiments\tsl_dataset\features.zip experiments\tsl_dataset\

Step 2 — train the model (~15 min)
  Open: experiments/bigru/train_bigru_v4b_local.ipynb → Run All

Step 3 — export ONNX (~30 sec)
  py -3.11 experiments\bigru\export_phase1_onnx.py

Step 4 — run demo
  cd codedemo && .venv\Scripts\activate
  $env:HOLISTIC_RECOGNIZER_MODE = "model"
  ...
  py -3.11 tools\holistic_live_dev_server.py
```

For LOSO-CV (long-term, resume-able):
```
  py -3.11 experiments\bigru\run_loso_cv.py
  # Let it run. Safe to kill and restart anytime.
```
