# TSL Recognition — Developer Handover

**Project:** Taiwan Sign Language (TSL) Recognition Research  
**Supervisor:** Sam Tsai (MiTAC)  
**Handover date:** 2026-08-17

---

## What is this project?

Research project investigating whether an existing sign language pipeline can
be adapted to recognize TSL well enough to serve as a real product —
specifically a kiosk at MRT stations where any deaf person can sign a transit
question and receive guidance in Traditional Chinese.

**This is not a finished product.** The pipeline direction is validated. The
critical unsolved problem is the **cross-signer gap**: a model trained on
corpus data performs noticeably worse on unseen real users (~54% vs 66%).
Solving that is the main blocker before this can be productized.

**Hard constraints (don't design around these):**
- Skeleton-only input — MediaPipe Holistic landmarks, no raw RGB video
- Edge device deployment — Jetson Nano class, no cloud, no GPU at inference
- Must work cross-signer — any deaf user, not just trained signers
- Full sentence recognition — user signs continuously, system decodes the whole utterance

---

## Repository layout

```
M:/tsl-recognition/
├── codedemo/                   # Real-time demo pipeline (webcam → prediction)
├── experiments/
│   ├── tsl_dataset/            # TSL corpus data + feature extraction scripts
│   ├── bigru/                  # Phase 1: isolated word recognition (main work)
│   ├── phoenix/                # CSLR experiments on PHOENIX dataset
│   ├── conformer/              # Conformer+CTC experiments
│   ├── tcn/                    # TCN baseline (same accuracy as BiGRU)
│   ├── gru/ lstm/ spoter/      # Earlier baselines — historical, do not use
│   ├── phase2_dataset/         # Sentence list for Phase 2 (not recorded yet)
│   ├── progressreport/         # Meeting reports and PDF progress reports
│   └── demo_server.py          # Legacy server (loads old bigru_phase1.onnx, port 8020)
│                               # Use codedemo/ server instead — see §2
├── reports/
│   ├── tts-survey/             # TTS technology survey (complete PDF)
│   └── yolo-pose-eval/         # YOLO Pose vs MediaPipe evaluation (complete PDF)
└── plans/                      # Early planning docs written before experiments.
                                # Do not treat as current — use this file instead.
```

---

## 1. Environment setup

**Python version:** 3.11. Always use `py -3.11` (not `python` or `py`) to make
sure you get the right interpreter. Verify with: `py -3.11 --version`

**CUDA:** Experiments use CUDA 12.1. If you have a different CUDA version,
adjust the `--index-url` in the torch install command below accordingly.

### Demo pipeline

The demo has its own isolated virtual environment. Run these once to set it up:

```powershell
cd M:\tsl-recognition\codedemo
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`.venv` is not tracked in git (it's in `.gitignore`). You must create it on each new machine by running the four commands above.

### Experiments

No dedicated venv for experiments — packages installed system-wide. If missing:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scikit-learn matplotlib jupyter
```

---

## 2. Run the demo

Open a new PowerShell window and run these commands **in order**:

```powershell
cd M:\tsl-recognition\codedemo
.venv\Scripts\activate
$env:HOLISTIC_RECOGNIZER_MODE = "model"
$env:HOLISTIC_MODEL_PATH      = "M:\tsl-recognition\experiments\bigru\artifacts\bigru_phase1_v4b.onnx"
$env:HOLISTIC_LABELS_PATH     = "M:\tsl-recognition\experiments\bigru\artifacts\labels_phase1.json"
py -3.11 tools\holistic_live_dev_server.py
```

Then open in Chrome: **http://localhost:8000/web/holistic-live/**  
Stop the server with `Ctrl+C`.

Both model files (`bigru_phase1_v4b.onnx` and `labels_phase1.json`) are already
in `experiments/bigru/artifacts/` — no need to generate them.

> **Note:** Without the env vars, the server runs in stub mode (mock predictions,
> no model loaded). Always set the three `$env:` lines before starting.

The model recognizes **45 isolated TSL words**. It works best when the user
signs one word at a time with a brief pause between signs.

---

## 3. Dataset

**Source:** Taiwan government TSL corpus — tslcorpus.moc.gov.tw  
**Content:** 404 videos, 5,242 sentences, 6,085 unique words

### First time on this machine — get the features

The training data (180-dim skeleton features) is **not in git** — the zip is
786 MB, which exceeds GitHub's file limit. Get it from one of two options:

**Option A — Download from shared Drive (fast, ~10 min):**
```
Ask Sam or the next researcher for the Google Drive link to features.zip.
Download and place at: experiments/tsl_dataset/features.zip
Then unzip:
```
```powershell
Expand-Archive M:\tsl-recognition\experiments\tsl_dataset\features.zip `
              M:\tsl-recognition\experiments\tsl_dataset\
```

**Option B — Regenerate from the corpus (slow, ~5 h, no Drive needed):**
```powershell
# Step 1: download corpus clips (~3 h)
py -3.11 experiments\tsl_dataset\collect_clips.py --uuid-file experiments\tsl_dataset\uuids.txt

# Step 2: extract skeleton features (~2 h)
py -3.11 experiments\tsl_dataset\build_features.py
```

Similarly, **model weights (`.pt`, `.onnx`) are not in git**. Retrain with:
```powershell
# Train v4b (~15 min, needs GPU)
# Open experiments/bigru/train_bigru_v4b_local.ipynb → Run All

# Then export to ONNX for the demo:
py -3.11 experiments\bigru\export_phase1_onnx.py
```

### What is already prepared

```
experiments/tsl_dataset/
├── features/           # 180-dim MediaPipe features — one .npy per clip
│                       # (NOT in git — see "get the features" above)
│   ├── AGAIN/
│   ├── BUY/
│   └── ... (45 word labels)
├── _api_cache/         # API response cache — no need to re-fetch
├── corpus_exploration.json  # Vocabulary frequency stats
├── explore_corpus.py   # Re-run only if you want updated corpus stats
├── feature_extractor.py    # Extracts MediaPipe features from video clips
└── build_features.py   # Runs extraction across the full dataset
```

**Stats:** 45 labels × ~527 clips each = 23,742 total (3× speed augmentation:
0.75×, 0.85×, 1.0×). 403 unique signers.

### What is NOT in git (too large)

| Path | Why missing | How to regenerate | Time |
|------|-------------|-------------------|------|
| `clips/` | ~12 GB | `py -3.11 experiments/tsl_dataset/collect_clips.py` | ~3 h |
| `_video_cache/` | Auto-created | Downloaded automatically during clip collection | — |
| `features_rtmw/` | RTMW experiment (superseded) | Not recommended — RTMW is worse than MediaPipe | — |

---

## 4. Reproducing Phase 1 training

All notebooks are in `experiments/bigru/`. Run them with Jupyter from the repo
root or open in VS Code.

### Training the best model (v4b)

Open `experiments/bigru/train_bigru_v4b_local.ipynb` and run all cells.

- Input: `experiments/tsl_dataset/features/` (45 labels, .npy files)
- Output: `experiments/bigru/artifacts/bigru_phase1_v4b.pt`
- Expected result: ~66.4% test accuracy after ~49 epochs
- Runtime: ~15 min on RTX 5070 Laptop

### Key experiment notebooks

Results are already saved in the output cells — open and scroll to the bottom.

| Notebook | What it does | Result |
|----------|-------------|--------|
| `train_bigru_v4b_local.ipynb` | Best model (already trained) | **66.4% test acc** |
| `crosssigner_holdout_test.ipynb` | Cross-signer evaluation on C15 | **54.1% cross-signer** |
| `feature_analysis_knn_tsne.ipynb` | kNN baseline + t-SNE charts | kNN 39.5% vs BiGRU 66.4% |
| `train_ctc_v1_local.ipynb` | BiGRU + CTC feasibility test | **WER 45.6%** — approach viable |

> **Other notebooks in `experiments/bigru/`** (v1–v5, RTMW ablation, etc.) are
> superseded or contain bugs. See `handover/CODE_GUIDE.docx` for the full list
> of what to use vs. ignore.

### Exporting to ONNX

```powershell
py -3.11 experiments\bigru\export_phase1_onnx.py
# Output: experiments/bigru/artifacts/bigru_phase1_v4b.onnx
```

The `.onnx` is already exported and committed. Re-run only if you retrain the model.

---

## 5. CSLR experiments (Phase 2 groundwork)

Because there is no TSL sentence dataset yet, PHOENIX was used as a proxy.
PHOENIX is a German sign language corpus (1,226 glosses, multisigner).

### PHOENIX results

| Model | Dev WER | Cross-signer WER |
|-------|---------|-----------------|
| BiGRU + CTC | 65.1% | 73.7% |
| **Conformer v1** | **54.7%** | **66.5%** |
| Conformer v2 (+ positional encoding) | 59.0% | worse than v1 |

**Why these numbers are not alarming:** PHOENIX has 1,226 glosses with only
~4 training samples per gloss. With TSL's transit vocabulary of ~50 words, the
same pipeline would achieve < 30% WER — vocabulary size is the dominant factor.

### Running PHOENIX experiments

Results are already saved in the notebook output cells. To re-run:

```
experiments/phoenix/train_ctc_phoenix.ipynb       # BiGRU+CTC baseline
experiments/conformer/train_ctc_conformer.ipynb   # Conformer v1 (best)
```

**Prerequisite:** PHOENIX features must exist at `experiments/phoenix/features/`.
If missing, run `experiments/phoenix/extract_phoenix_features.py` first (~30 min).
The raw video dataset at `experiments/phoenix/phoenix2014-release/` is partially
downloaded — re-run the extractor only if the features folder is empty.

---

## 6. Unresolved blockers

### 6.1 Cross-signer gap — root cause unknown (most important)

Within-signer accuracy: **66.4%**  
Cross-signer accuracy (C15 holdout): **54.1%**  
Gap: **12.3 percentage points**

LOSO-CV (Leave-One-Signer-Out cross-validation) was started to find the root
cause but was interrupted after completing only 1 of 403 signers. The full run
takes approximately 137 hours on the current hardware.

**To resume LOSO-CV:**

```powershell
# Run from repo root — auto-skips signers already done, safe to stop/restart
py -3.11 experiments\bigru\run_loso_cv.py
```

Runtime: ~20 min per signer × 403 signers = ~137 hours total. Run overnight.  
Completed so far: 1 signer (`artifacts/loso_cv/signer_G1C1.json`, acc 64.7%).

**When all 403 folds are done**, open `experiments/bigru/loso_cv_analysis.ipynb`
and run all cells — produces the per-signer chart and root-cause diagnosis.

### 6.2 No TSL sentence data collected

Phase 2 (continuous sentence recognition) needs real TSL sentences.
A sentence list is ready: `experiments/phase2_dataset/sentences.txt`
(102 transit-domain sentences).

Minimum needed to start training: ~200 sentences × 5 diverse signers.
"Diverse" means signers who are not already in the corpus (i.e., real users,
not researchers).

### 6.3 Conformer top-50 experiment inconclusive

The hypothesis was: reduce PHOENIX to the top-50 most frequent glosses to
simulate TSL's ~50-word domain. The strict filter leaves only 73 training
samples — model collapses to 100% WER.

PHOENIX is not a valid proxy for small-vocabulary evaluation. The only real
test will be on actual TSL sentence data.

---

## 7. Next steps (in priority order)

**1. Understand the cross-signer gap**  
Resume LOSO-CV (see §6.1). This tells you whether the gap is concentrated in
specific signers (style outliers) or specific words (feature/data problem).
Without this, you're guessing at what to fix.

**2. Collect TSL sentence data**  
Use the sentence list in `experiments/phase2_dataset/sentences.txt`. Record
with ≥ 5 signers who haven't been in the corpus. This unlocks Phase 2 training
directly on TSL — no more German proxy data.

**3. Train Conformer+CTC on TSL sentences**  
Use `experiments/conformer/train_ctc_conformer.ipynb` as the starting template.
Warm-start from `bigru_phase1_v4b.pt` (the encoder weights transfer). This is
the most direct path to the full-sentence kiosk product.

---

## 8. Decisions made — and why

These decisions were made based on experiments. Don't reverse them without
running a new controlled experiment to confirm.

| Decision | Why |
|----------|-----|
| Use MediaPipe, not RTMW or DWPose | Proper holdout test (2026-08-08): RTMW cross-signer 48.5% vs MediaPipe 54.1% — MediaPipe wins by 5.6pp. MediaPipe also runs in-browser (WASM); RTMW requires server-side GPU. |
| Skeleton-only, no raw video CNN | Edge device (Jetson Nano) has no GPU at inference. MediaPipe Holistic runs at 30 fps on CPU. |
| CTC loss, not frame-level classifier | Frame-level classifier requires the user to pause between words. CTC decodes continuous signing without frame-level annotations. |
| No weighted CrossEntropy (v4b) | v4 experiment: weighted loss forces the model to over-invest in minority classes that have too few samples. Removing it gained +10pp. |
| C15 as permanent cross-signer holdout | C15 has the most diverse coverage (35 words, 101 clips). Never include C15 in training — it is the cross-signer benchmark. |

---

## 9. Research reports produced

| Report | File | Status |
|--------|------|--------|
| Open-source TTS survey (Mandarin/Traditional Chinese) | `reports/tts-survey/main.pdf` | Complete |
| YOLO Pose vs MediaPipe evaluation for TSL | `reports/yolo-pose-eval/YoLoResearch.pdf` | Complete |
| CSLR feasibility analysis (PHOENIX results) | `experiments/phoenix/report/main.pdf` | Complete |
| Pipeline progress report (for ITRI visit, 2026-07-15) | `experiments/progressreport/Pipeline_report/report_pipeline_07-15.pdf` | Complete |
