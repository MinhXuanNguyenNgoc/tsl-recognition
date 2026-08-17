"""
Quick sanity check for extracted PHOENIX archive structure.

Usage:
    py -3.11 experiments/phoenix/verify_phoenix_structure.py --phoenix-root M:/path/to/PHOENIX-2014-T
"""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phoenix-root", type=Path, required=True)
    args = parser.parse_args()

    root = args.phoenix_root
    print(f"Checking: {root}\n")
    ok = True

    # Check annotation CSVs
    csv_candidates = [
        "annotations/manual/PHOENIX-2014-T.train.corpus.csv",
        "annotations/manual/PHOENIX-2014-T.dev.corpus.csv",
        "annotations/manual/PHOENIX-2014-T.test.corpus.csv",
        "annotations/manual/train.corpus.csv",
        "annotations/manual/dev.corpus.csv",
        "annotations/manual/test.corpus.csv",
    ]
    found_csvs = [p for p in csv_candidates if (root / p).exists()]
    if found_csvs:
        print("Annotation CSVs found:")
        for p in found_csvs:
            size = (root / p).stat().st_size
            print(f"  {p}  ({size:,} bytes)")
    else:
        print("ERROR: No annotation CSVs found under annotations/manual/")
        ok = False

    print()

    # Check frame folder
    frame_candidates = [
        "features/fullFrame-210x260px",
        "features/fullFrame-260x210px",
        "images",
    ]
    found_frames = None
    for fc in frame_candidates:
        p = root / fc
        if p.exists():
            found_frames = p
            break

    if found_frames:
        print(f"Frame root: {found_frames}")
        splits = [d for d in found_frames.iterdir() if d.is_dir()]
        for split_dir in sorted(splits):
            sample_dirs = list(split_dir.iterdir())
            # Count total PNG folders (may be nested under signer dirs)
            all_folders = []
            for d in sample_dirs:
                if d.is_dir():
                    # Could be signer/sentence or direct sentence
                    sub = list(d.glob("*/"))
                    if sub and list(sub[0].glob("*.png")):
                        all_folders.extend(sub)
                    elif list(d.glob("*.png")):
                        all_folders.append(d)
            sample_png = all_folders[0] if all_folders else None
            n_pngs = len(list(sample_png.glob("*.png"))) if sample_png else 0
            print(f"  {split_dir.name}/  folders~{len(all_folders)}  sample_pngs={n_pngs}")
    else:
        print("ERROR: No frame folder found (expected features/fullFrame-210x260px)")
        ok = False

    print()
    if ok:
        print("OK — structure looks good. Ready to run extract_phoenix_features.py")
        print()
        print("Next step:")
        print(f"  py -3.11 experiments/phoenix/extract_phoenix_features.py --phoenix-root {root} --dry-run")
    else:
        print("FAIL — fix the errors above before extracting features.")


if __name__ == "__main__":
    main()
