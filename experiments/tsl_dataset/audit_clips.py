"""
Audit clip counts per label and optionally prune weak labels.

Usage:
    py -3.11 experiments/tsl_dataset/audit_clips.py
    py -3.11 experiments/tsl_dataset/audit_clips.py --threshold 100
    py -3.11 experiments/tsl_dataset/audit_clips.py --threshold 100 --prune
"""

import argparse
import shutil
import sys
from pathlib import Path

CLIPS_DIR = Path(__file__).parent / "clips"


def audit(threshold: int) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    if not CLIPS_DIR.exists():
        print(f"ERROR: clips/ directory not found at {CLIPS_DIR}")
        sys.exit(1)

    labels = []
    for label_dir in sorted(CLIPS_DIR.iterdir()):
        if label_dir.is_dir():
            count = len(list(label_dir.glob("*.mp4")))
            labels.append((label_dir.name, count))

    strong = [(name, n) for name, n in labels if n >= threshold]
    weak   = [(name, n) for name, n in labels if n < threshold]
    return strong, weak


def print_report(strong: list, weak: list, threshold: int) -> None:
    total_clips = sum(n for _, n in strong) + sum(n for _, n in weak)
    print(f"\nClip audit — threshold: {threshold} clips")
    print(f"{'='*45}")

    print(f"\n KEEP ({len(strong)} labels, {sum(n for _, n in strong)} clips)")
    print(f"  {'Label':<22} {'Clips':>6}")
    print(f"  {'-'*30}")
    for name, n in strong:
        print(f"  {name:<22} {n:>6}")

    if weak:
        print(f"\n WEAK — below threshold ({len(weak)} labels, {sum(n for _, n in weak)} clips)")
        print(f"  {'Label':<22} {'Clips':>6}")
        print(f"  {'-'*30}")
        for name, n in weak:
            print(f"  {name:<22} {n:>6}  ← prune")

    print(f"\n{'='*45}")
    print(f"  Total labels : {len(strong) + len(weak)}")
    print(f"  Keep         : {len(strong)}")
    print(f"  Prune        : {len(weak)}")
    print(f"  Total clips  : {total_clips}")
    print(f"  Usable clips : {sum(n for _, n in strong)}")


def prune(weak: list[tuple[str, int]]) -> None:
    if not weak:
        print("\nNothing to prune.")
        return

    print(f"\nPruning {len(weak)} weak label(s)...")
    for name, n in weak:
        label_dir = CLIPS_DIR / name
        shutil.rmtree(label_dir)
        print(f"  Removed {label_dir.name}/ ({n} clips)")
    print("Done.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Audit TSL clip counts per label")
    parser.add_argument(
        "--threshold", type=int, default=100,
        help="Minimum clips per label to keep (default: 100)"
    )
    parser.add_argument(
        "--prune", action="store_true",
        help="Delete label directories that fall below the threshold"
    )
    args = parser.parse_args()

    strong, weak = audit(args.threshold)
    print_report(strong, weak, args.threshold)

    if args.prune:
        if not weak:
            return
        confirm = input(f"\nDelete {len(weak)} label(s)? [y/N] ").strip().lower()
        if confirm == "y":
            prune(weak)
        else:
            print("Aborted.")


if __name__ == "__main__":
    main()
