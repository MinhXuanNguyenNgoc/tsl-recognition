# TSL Dataset Pipeline

Reusable pipeline for collecting and preparing TSL word clips from the government corpus.

## Pipeline Overview

```
Step 1: explore_corpus.py     → understand vocabulary and sentence stats
Step 2: collect_clips.py      → download videos + cut word clips
Step 3: audit_clips.py        → check clip counts, prune weak labels  [TODO]
Step 4: feature_extractor.py  → extract 180-dim skeleton features     [TODO]
Step 5: build_features.py     → build feature dataset for training    [TODO]
```

## Step 1 — Explore Corpus

```powershell
py -3.11 experiments/tsl_dataset/explore_corpus.py --all
```

Outputs `corpus_exploration.json` with vocabulary frequency, sentence stats, top words.
Use this to decide which words to target in Step 2.

**Current results (2026-07-06):**
- 342 videos, 5,242 sentences, 6,085 unique words
- 40 words with 50+ occurrences → selected as Phase 1 vocabulary

## Step 2 — Collect Clips

```powershell
py -3.11 experiments/tsl_dataset/collect_clips.py --uuid-file experiments/tsl_dataset/uuids.txt
```

For each UUID: fetches API annotation → downloads video → cuts one clip per word occurrence.
Speed augmentation: 3 speeds (0.75×, 0.85×, 1.0×) applied automatically.

**To change target vocabulary:** edit `TARGET_WORDS` in `collect_clips.py`.
Each entry: `"Chinese word": "LABEL_NAME"`.

**Current results (2026-07-06):** 23,772 clips across 47 labels.

**Output structure:**
```
clips/
  SELF/    G2D1P1_000_x075.mp4, G2D1P1_000_x085.mp4, ...
  GO/      ...
  WORK/    ...
  ...
```

## Step 3 — Audit Clips (TODO)

Script `audit_clips.py` will:
- Print clip counts per label
- Flag labels below a minimum threshold (recommended: 100 clips)
- Option to prune weak labels

**Known weak labels (as of 2026-07-06):**
- LOST: 15 clips — drop from Phase 1
- RESTROOM: 15 clips — drop from Phase 1
- WHERE: 117 clips — borderline, keep for now

## Step 4 — Feature Extractor (TODO)

Script `feature_extractor.py` will extract 180-dim skeleton features per frame:

| Group | Landmarks | Dims |
|-------|-----------|------|
| Hands | 21 keypoints × (x,y) × 2 hands | 84 |
| Body | 8 key joints × (x,y) | 16 |
| Face | eyebrows (20) + mouth (20) × (x,y) | 80 |
| **Total** | | **180** |

Normalization: coordinates relative to shoulder midpoint, scaled by shoulder width.
Requires: `codedemo/mediapipe/models/holistic_landmarker.task` (not in git, ~14MB).

## Step 5 — Build Feature Dataset (TODO)

Runs MediaPipe on all clips → saves feature sequences as numpy arrays.
Output: one `.npy` file per clip, organized by label.

---

## What's in Git vs What to Regenerate

| Path | In git? | How to regenerate |
|------|---------|-------------------|
| `uuids.txt` | Yes | — |
| `corpus_exploration.json` | Yes | Step 1 |
| `clips/` | No (large) | Step 2 (~2–3 hrs) |
| `_video_cache/` | No (large) | Auto during Step 2 |
| `_api_cache/` | No | Auto during Step 1 or 2 |

## Current Status

- [x] Step 1 — corpus explored
- [x] Step 2 — 23,772 clips collected (40 words, 45 usable labels)
- [ ] Step 3 — audit script not yet written
- [ ] Step 4 — feature extractor not yet written
- [ ] Step 5 — build script not yet written
