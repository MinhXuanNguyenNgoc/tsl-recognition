# TSL Recognition Research

Investigating the feasibility of building a **Taiwan Sign Language (TSL) recognition system** by adapting existing sign language pipelines to TSL — skeleton-based, edge-compatible, no GPU required.

## Research Question

Can a skeleton-based (MediaPipe Holistic) pipeline achieve continuous TSL recognition on an edge device, and what is the data bottleneck?

## Status

| Phase | Task | Result |
|-------|------|--------|
| Phase 1 | Isolated word recognition (45 words, BiGRU) | **66.4% within-signer, 44.9% cross-signer** |
| Phase 1 | Cross-signer held-out test (C15, 18 words) | 18-word vocabulary locked for Phase 2 |
| Phase 2 | CTC smoke test (pseudo-sentences) | WER 45.6% — architecture viable |
| Phase 2 | PHOENIX-2014 skeleton validation | *in progress* |

**Key finding:** Data diversity is the bottleneck, not the architecture. Cross-signer gap (21.5pp) is driven by insufficient signer variety in the TSL corpus, not model capacity.

## Repository Structure

```
.
├── experiments/
│   ├── bigru/              # BiGRU Phase 1 training notebooks + CTC smoke test
│   ├── tcn/                # TCN baseline (66.3%, same ceiling as BiGRU)
│   ├── gru/                # Early GRU experiments (archived)
│   ├── lstm/               # Early LSTM experiments (archived)
│   ├── spoter/             # SPOTER experiments
│   ├── tsl_dataset/        # Dataset pipeline: download, extract, build features
│   ├── phase2_dataset/     # Phase 2 sentence list + generator
│   ├── phoenix/            # PHOENIX-2014 skeleton-CTC validation (upcoming)
│   ├── shared/             # Shared data loader
│   └── progressreport/     # Meeting notes, reports
├── codedemo/               # Computex 2026 demo app (MediaPipe browser pipeline)
├── codebase/               # SPOTER reference codebase
├── report/                 # Pipeline research report (LaTeX)
├── reportCurrentASLModel/  # ASL model survey (LaTeX)
└── plans/                  # Milestone plan documents
```

## Architecture

```
Webcam → MediaPipe HolisticLandmarker → 180-dim skeleton features
       → BiGRU encoder → CTC head → gloss sequence → LLM → Chinese text
```

**Constraints (Sam's hard requirements):**
- Edge device, no GPU, no cloud
- Skeleton-based only (no raw RGB video)
- Real-time webcam input

## Phase 1 Experiment History

| Version | Test Acc | Key change |
|---------|----------|------------|
| v1 | 94% (fake) | Baseline — data leakage |
| v2 | 59% | Fixed signer split |
| v3 | 53% | + Velocity features (360-dim) |
| v4 | 56.4% | + Augmentation + weighted CE |
| v4b | **66.4%** | Remove weighted CE — best result |
| TCN v1 | 66.3% | Dilated Conv1D — same ceiling |

## Phase 2 Vocabulary (18 words, from cross-signer test)

`BUY FINISH IF NEED RECENTLY SELF THEY THIS WILL GREAT YOU BEFORE GO HE NOW WANT WE WHERE`

## Large Files (on Drive, not in this repo)

- `experiments/tsl_dataset/features/` — 23,742 `.npy` feature files
- `experiments/tsl_dataset/clips/` — 404 `.mp4` word clips
- `experiments/bigru/artifacts/*.pt` — model checkpoints

## Setup

```bash
cd experiments
python -m venv .venv
.venv\Scripts\activate
pip install torch numpy scikit-learn matplotlib
```
