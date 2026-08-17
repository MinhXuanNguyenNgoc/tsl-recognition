"""
Batch feature extractor for RWTH-PHOENIX-Weather 2014 (and 2014-T).

Reads PNG frame folders → MediaPipe Holistic → 180-dim features → .npy files.

Usage:
    # Dry run (prints stats, writes nothing):
    py -3.11 experiments/phoenix/extract_phoenix_features.py --phoenix-root M:/path/to/PHOENIX --dry-run

    # Full extraction, 4 parallel workers (default):
    py -3.11 experiments/phoenix/extract_phoenix_features.py --phoenix-root M:/path/to/PHOENIX

    # Fewer workers to keep machine light:
    py -3.11 experiments/phoenix/extract_phoenix_features.py --phoenix-root M:/path/to/PHOENIX --workers 2

Output layout:
    experiments/phoenix/features/{train,dev,test}/{sample_id}.npy  — shape (T, 180)
    experiments/phoenix/manifest.json                               — split metadata + gloss labels

PHOENIX CSV format (auto-detected, pipe-separated):
    PHOENIX-2014  : id | folder | signer | annotation
    PHOENIX-2014-T: name | video | start | end | speaker | orth | translation

Feature format (180-dim, identical to TSL pipeline):
    Left hand  : 21 kp x (x,y) = 42 dims
    Right hand : 21 kp x (x,y) = 42 dims
    Body       :  8 kp x (x,y) = 16 dims  (shoulders, elbows, wrists, hips)
    Face       : 40 kp x (x,y) = 80 dims  (eyebrows + mouth outline)

Normalization: origin = midpoint(shoulders), scale = shoulder width.
Frames where pose is not detected are dropped.
"""

import argparse
import csv
import json
import math
import multiprocessing as mp_proc
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# ── MediaPipe setup ──────────────────────────────────────────────────────────

BaseOptions = mp.tasks.BaseOptions
HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
VisionTaskRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = (
    Path(__file__).parent.parent.parent
    / "codedemo" / "mediapipe" / "models" / "holistic_landmarker.task"
)

FEATURE_DIM = 180
BODY_IDX = [11, 12, 13, 14, 15, 16, 23, 24]
FACE_IDX = [
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]

RESIZE_W, RESIZE_H = 640, 360


def make_landmarker(model_path: Path = MODEL_PATH) -> HolisticLandmarker:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Copy holistic_landmarker.task to codedemo/mediapipe/models/"
        )
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionTaskRunningMode.IMAGE,
        min_face_detection_confidence=0.5,
        min_face_suppression_threshold=0.3,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_suppression_threshold=0.3,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )
    return HolisticLandmarker.create_from_options(options)


# ── Per-frame feature extraction ─────────────────────────────────────────────

def _frame_features(result) -> np.ndarray | None:
    pose = result.pose_landmarks
    if not pose or len(pose) < 25:
        return None

    ls, rs = pose[11], pose[12]
    ox = (ls.x + rs.x) / 2
    oy = (ls.y + rs.y) / 2
    scale = math.sqrt((ls.x - rs.x) ** 2 + (ls.y - rs.y) ** 2)
    if scale < 1e-6:
        return None

    def norm(p):
        return [(p.x - ox) / scale, (p.y - oy) / scale]

    features: list[float] = []

    for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
        if hand:
            for p in hand:
                features.extend(norm(p))
        else:
            features.extend([0.0] * 42)

    for i in BODY_IDX:
        features.extend(norm(pose[i]))

    face = result.face_landmarks
    if face and len(face) > max(FACE_IDX):
        for i in FACE_IDX:
            features.extend(norm(face[i]))
    else:
        features.extend([0.0] * 80)

    return np.array(features, dtype=np.float32)


def extract_frame_folder(folder: Path, landmarker: HolisticLandmarker) -> np.ndarray:
    """Read sorted PNGs from folder → shape (T, 180). Drops frames with no pose."""
    png_files = sorted(folder.glob("*.png"))
    if not png_files:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    frames: list[np.ndarray] = []
    for png_path in png_files:
        bgr = cv2.imread(str(png_path))
        if bgr is None:
            continue
        bgr = cv2.resize(bgr, (RESIZE_W, RESIZE_H))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        feat = _frame_features(result)
        if feat is not None:
            frames.append(feat)

    if not frames:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return np.stack(frames)


# ── Multiprocessing worker ────────────────────────────────────────────────────
# Each worker process holds one landmarker in a module-level global.
# On Windows, multiprocessing uses 'spawn' so all globals are re-initialized
# per process — no shared state issues.

_worker_landmarker: HolisticLandmarker | None = None
_worker_model_path: str = ""


def _worker_init(model_path_str: str) -> None:
    global _worker_landmarker, _worker_model_path
    _worker_model_path = model_path_str
    _worker_landmarker = make_landmarker(Path(model_path_str))


def _process_one(task: tuple) -> dict:
    """Process a single sample. Called inside worker process."""
    sample_id, folder_str, out_path_str, glosses, signer, skip_existing = task

    out_path = Path(out_path_str)
    folder = Path(folder_str)

    if skip_existing and out_path.exists():
        existing = np.load(out_path_str)
        return {"status": "skipped", "id": sample_id, "n_frames": existing.shape[0],
                "glosses": glosses, "signer": signer, "file": out_path_str}

    if not folder.exists():
        return {"status": "missing", "id": sample_id}

    features = extract_frame_folder(folder, _worker_landmarker)
    n_detected = features.shape[0]

    if n_detected == 0:
        return {"status": "empty", "id": sample_id}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path_str, features)
    return {"status": "ok", "id": sample_id, "n_frames": n_detected,
            "glosses": glosses, "signer": signer, "file": out_path_str}


# ── PHOENIX CSV parsing ───────────────────────────────────────────────────────

def _find_csv_files(phoenix_root: Path) -> dict[str, Path]:
    candidates = {
        "train": [
            "annotations/manual/PHOENIX-2014-T.train.corpus.csv",
            "annotations/manual/train.corpus.csv",
        ],
        "dev": [
            "annotations/manual/PHOENIX-2014-T.dev.corpus.csv",
            "annotations/manual/dev.corpus.csv",
        ],
        "test": [
            "annotations/manual/PHOENIX-2014-T.test.corpus.csv",
            "annotations/manual/test.corpus.csv",
        ],
    }
    found = {}
    for split, paths in candidates.items():
        for p in paths:
            full = phoenix_root / p
            if full.exists():
                found[split] = full
                break
    return found


def _parse_csv(csv_path: Path, split: str) -> list[dict]:
    """Parse PHOENIX CSV. Returns list of {id, folder_rel, glosses, signer}.

    PHOENIX-2014 multisigner format (confirmed):
        id | folder | signer | annotation
    PHOENIX-2014-T format:
        name | video | start | end | speaker | orth | translation

    folder_rel is relative to fullFrame-210x260px/{split}/.
    """
    FILTER_TOKENS = {"__ON__", "__OFF__", "__EMOTION__", "__LEFTHAND__", "__PU__"}

    rows = []
    with open(csv_path, encoding="utf-8") as f:
        sample = f.read(4096)
        f.seek(0)
        delimiter = "|" if "|" in sample else "\t"
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items()}

            glosses_raw = row.get("annotation") or row.get("orth") or ""
            glosses = [g for g in glosses_raw.split() if g and g not in FILTER_TOKENS]

            folder_col = row.get("folder") or row.get("video") or ""
            folder_rel = folder_col.replace("/*.png", "").strip()

            sample_id = row.get("id") or row.get("name") or ""

            if not sample_id or not folder_rel or not glosses:
                continue

            rows.append({
                "id": sample_id,
                "folder_rel": folder_rel,
                "glosses": glosses,
                "signer": row.get("signer") or row.get("speaker") or "",
            })
    return rows


def _find_frame_root(phoenix_root: Path) -> Path | None:
    for candidate in [
        phoenix_root / "features" / "fullFrame-210x260px",
        phoenix_root / "features" / "fullFrame-260x210px",
        phoenix_root / "images",
    ]:
        if candidate.exists():
            return candidate
    return None


# ── Main extraction loop ──────────────────────────────────────────────────────

def run(
    phoenix_root: Path,
    output_dir: Path,
    splits: list[str],
    dry_run: bool,
    skip_existing: bool,
    model_path: Path,
    workers: int,
) -> None:
    csv_files = _find_csv_files(phoenix_root)
    if not csv_files:
        print(f"ERROR: No annotation CSVs found under {phoenix_root}/annotations/manual/")
        sys.exit(1)

    frame_root = _find_frame_root(phoenix_root)
    if frame_root is None:
        print(f"ERROR: Cannot find frame folder under {phoenix_root}/features/")
        sys.exit(1)

    print(f"PHOENIX root : {phoenix_root}")
    print(f"Frame root   : {frame_root}")
    print(f"Output dir   : {output_dir}")
    print(f"Splits       : {splits}")
    print(f"Workers      : {workers}")
    print(f"Dry run      : {dry_run}")
    print()

    manifest: dict[str, list[dict]] = {}
    grand_total = grand_skipped = grand_empty = grand_missing = 0

    for split in splits:
        if split not in csv_files:
            print(f"[{split}] No CSV found, skipping.")
            continue

        rows = _parse_csv(csv_files[split], split)
        print(f"[{split}] {len(rows)} samples in CSV")

        split_out = output_dir / split
        if not dry_run:
            split_out.mkdir(parents=True, exist_ok=True)

        if dry_run:
            for i, row in enumerate(rows[:10]):
                folder = frame_root / split / row["folder_rel"]
                n_pngs = len(list(folder.glob("*.png"))) if folder.exists() else 0
                print(f"  [{i:04d}] {row['id']}  pngs={n_pngs}  glosses={row['glosses'][:4]}...")
            if len(rows) > 10:
                print(f"  ... and {len(rows) - 10} more")
            grand_total += len(rows)
            continue

        # Build task list for this split
        tasks = []
        for row in rows:
            safe_id = row["id"].replace("/", "_").replace("\\", "_")
            out_path = split_out / f"{safe_id}.npy"
            folder = frame_root / split / row["folder_rel"]
            tasks.append((
                row["id"],
                str(folder),
                str(out_path),
                row["glosses"],
                row["signer"],
                skip_existing,
            ))

        # Run with worker pool
        split_manifest = []
        n_ok = n_skipped = n_empty = n_missing = 0

        with mp_proc.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=(str(model_path),),
        ) as pool:
            for i, result in enumerate(pool.imap_unordered(_process_one, tasks, chunksize=4)):
                status = result["status"]
                if status == "ok":
                    n_ok += 1
                    grand_total += 1
                    split_manifest.append({
                        "id": result["id"],
                        "file": result["file"],
                        "glosses": result["glosses"],
                        "signer": result["signer"],
                        "n_frames": result["n_frames"],
                    })
                elif status == "skipped":
                    n_skipped += 1
                    grand_skipped += 1
                    split_manifest.append({
                        "id": result["id"],
                        "file": result["file"],
                        "glosses": result["glosses"],
                        "signer": result["signer"],
                        "n_frames": result["n_frames"],
                    })
                elif status == "empty":
                    n_empty += 1
                    grand_empty += 1
                    print(f"  WARN no pose: {result['id']}")
                elif status == "missing":
                    n_missing += 1
                    grand_missing += 1
                    print(f"  WARN missing: {result['id']}")

                if (i + 1) % 200 == 0:
                    print(f"  [{split}] {i + 1}/{len(tasks)}  ok={n_ok} skip={n_skipped} empty={n_empty}")

        manifest[split] = split_manifest
        print(f"[{split}] done — ok={n_ok} skipped={n_skipped} empty={n_empty} missing={n_missing}\n")

    if not dry_run:
        manifest_path = output_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"Manifest: {manifest_path}")

    print(f"\nTotal extracted : {grand_total}")
    print(f"Skipped (exist) : {grand_skipped}")
    print(f"Empty/missing   : {grand_empty + grand_missing}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    here = Path(__file__).parent
    default_output = here / "features"

    parser = argparse.ArgumentParser(description="Extract PHOENIX features -> 180-dim .npy")
    parser.add_argument("--phoenix-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"],
                        choices=["train", "dev", "test"])
    parser.add_argument("--dry-run", action="store_true",
                        help="Print stats only, do not run MediaPipe or write files")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel worker processes (default: 4)")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    run(
        phoenix_root=args.phoenix_root,
        output_dir=args.output_dir,
        splits=args.splits,
        dry_run=args.dry_run,
        skip_existing=args.skip_existing,
        model_path=args.model,
        workers=args.workers,
    )


if __name__ == "__main__":
    # Required on Windows for multiprocessing with 'spawn' start method
    mp_proc.freeze_support()
    main()
