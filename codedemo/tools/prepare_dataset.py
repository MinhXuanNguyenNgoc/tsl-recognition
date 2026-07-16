"""
One-shot dataset preparation script.

Does two things:
  1. Re-assigns val/test splits to existing signer_1 samples in manifest.json
  2. Labels the 18 signer_2 Taipei101 files and adds them to the manifest

Run from codedemo/ directory:
    py -3.11 tools/prepare_dataset.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# ── Resolve paths ──────────────────────────────────────────────────────────────
CODEDEMO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODEDEMO))

from training.config import create_default_config
from training.tools.label_sessions import label_exported_artifact

config = create_default_config()
MANIFEST = config.paths.dataset_manifest
CAPTURES = MANIFEST.parent / "captures"
TSL_DATA = CODEDEMO / "tsl_data"

# ── Step 1: Fix splits in existing manifest ────────────────────────────────────

print("=" * 60)
print("STEP 1 — Re-assigning splits for existing signer_1 samples")
print("=" * 60)

with open(MANIFEST, encoding="utf-8") as f:
    manifest = json.load(f)

samples = manifest["samples"]

# Collect sample_ids per gloss (in stable order)
from collections import defaultdict
by_gloss: dict[str, list[int]] = defaultdict(list)
for i, s in enumerate(samples):
    by_gloss[s["gloss"]].append(i)

# Assignment rules for signer_1 (signer_2 will be added separately)
# HOW_TO_GO (10): all train — signer_2 covers val/test
# MY_PHONE_LOST (30): last 10 → val(5) + test(5)
# WHERE_IS_RESTROOM (15): last 4 → val(2) + test(2)
# CANT_EXIT (15): last 4 → val(2) + test(2)

def assign_splits(indices: list[int], n_val: int, n_test: int) -> None:
    """Assigns the last n_test as test, next n_val as val, rest as train."""
    for pos, idx in enumerate(reversed(indices)):
        if pos < n_test:
            samples[idx]["split"] = "test"
        elif pos < n_test + n_val:
            samples[idx]["split"] = "val"
        else:
            samples[idx]["split"] = "train"

gloss_splits = {
    "HOW_TO_GO_TAIPEI_101_STATION": (0, 0),   # all train — signer_2 covers val/test
    "MY_PHONE_LOST":                (5, 5),
    "WHERE_IS_THE_RESTROOM":        (2, 2),
    "CANT_EXIT_THE_STATION":        (2, 2),
}

for gloss, (n_val, n_test) in gloss_splits.items():
    indices = by_gloss.get(gloss, [])
    assign_splits(indices, n_val, n_test)
    counts = {"train": 0, "val": 0, "test": 0}
    for i in indices:
        counts[samples[i]["split"]] += 1
    print(f"  {gloss}")
    print(f"    train={counts['train']}  val={counts['val']}  test={counts['test']}")

with open(MANIFEST, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print(f"\n  Manifest updated: {MANIFEST}")

# ── Step 2: Label signer_2 files ───────────────────────────────────────────────

print()
print("=" * 60)
print("STEP 2 — Labeling 18 signer_2 Taipei101 files")
print("=" * 60)

S2_DIR = TSL_DATA / "1-Taipei101" / "signer_2"
s2_files = sorted(S2_DIR.glob("*.json"), key=lambda p: p.name)

if not s2_files:
    print(f"  ERROR: No JSON files found in {S2_DIR}")
    sys.exit(1)

print(f"  Found {len(s2_files)} files in {S2_DIR.relative_to(CODEDEMO)}")

for i, fpath in enumerate(s2_files):
    split = "val" if i < 9 else "test"
    created = label_exported_artifact(
        input_path=fpath,
        signer_id="signer_2",
        split=split,
        gloss=None,
        segment_labels={"segment-1": "HOW_TO_GO_TAIPEI_101_STATION"},
        manifest_path=MANIFEST,
        output_dir=CAPTURES,
    )
    for s in created:
        print(f"  [{split:5s}] {s.sample_id}")

# ── Summary ────────────────────────────────────────────────────────────────────

print()
print("=" * 60)
print("SUMMARY")
print("=" * 60)

with open(MANIFEST, encoding="utf-8") as f:
    manifest = json.load(f)

from collections import Counter
split_counts: Counter = Counter()
gloss_split: dict[str, Counter] = defaultdict(Counter)
signer_split: dict[str, Counter] = defaultdict(Counter)

for s in manifest["samples"]:
    split_counts[s["split"]] += 1
    gloss_split[s["gloss"]][s["split"]] += 1
    signer_split[s["signer_id"]][s["split"]] += 1

print(f"\n  Total: {len(manifest['samples'])} samples")
print(f"  train={split_counts['train']}  val={split_counts['val']}  test={split_counts['test']}")

print("\n  By class:")
for gloss, counts in sorted(gloss_split.items()):
    print(f"    {gloss}")
    print(f"      train={counts['train']}  val={counts['val']}  test={counts['test']}")

print("\n  By signer:")
for signer, counts in sorted(signer_split.items()):
    print(f"    {signer}: train={counts['train']}  val={counts['val']}  test={counts['test']}")

print("\n  Done. Next step:")
print("    py -3.11 -m training.preprocess.build_feature_dataset")
