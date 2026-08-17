"""
PHOENIX feature extractor v2 — 308-dim per frame.

Extends v1 (180-dim skeleton) with CNN hand features:
    Left hand  : 21 kp × (x,y) = 42  dims  (shoulder-normalised skeleton)
    Right hand : 21 kp × (x,y) = 42  dims
    Body       :  8 kp × (x,y) = 16  dims
    Face       : 40 kp × (x,y) = 80  dims
    Left CNN   : MobileNetV3-Small 576→64 projection = 64 dims
    Right CNN  : same                                 = 64 dims
    ─────────────────────────────────────────────────────────────
    Total                                            = 308 dims

The CNN projection matrix is a fixed random orthogonal matrix (seed=42).
It is saved alongside the features so training can inspect it.

Usage:
    py -3.11 experiments/phoenix/extract_phoenix_features_v2.py \
        --phoenix-root M:/tsl-recognition/phoenix2014-release/phoenix-2014-multisigner \
        --workers 2

Output:
    experiments/phoenix/features_v2/{train,dev,test}/*.npy   shape (T, 308)
    experiments/phoenix/features_v2/manifest_v2.json
    experiments/phoenix/features_v2/cnn_projection.pt        (576, 64) fixed matrix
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
import torch
import torchvision.models as tv_models
import torchvision.transforms as T

# ── Constants ─────────────────────────────────────────────────────────────────

FEATURE_DIM  = 308
HAND_CNN_DIM = 64      # per hand, after projection
MV3_POOL_DIM = 576     # MobileNetV3-Small adaptive-avg-pool output
HAND_CROP_PX = 56      # hand crop size fed to CNN
HAND_PADDING = 0.30    # fraction of bbox size to pad on each side
PROJ_SEED    = 42

BODY_IDX = [11, 12, 13, 14, 15, 16, 23, 24]
FACE_IDX = [
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]

RESIZE_W, RESIZE_H = 640, 360

MODEL_PATH = (
    Path(__file__).parent.parent.parent
    / "codedemo" / "mediapipe" / "models" / "holistic_landmarker.task"
)

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── Projection matrix (computed once, saved, reused) ─────────────────────────

def make_projection_matrix(out_path: Path) -> torch.Tensor:
    """Create fixed random orthogonal projection (576→64) and save to disk."""
    rng = torch.Generator()
    rng.manual_seed(PROJ_SEED)
    raw = torch.randn(MV3_POOL_DIM, HAND_CNN_DIM, generator=rng)
    proj, _ = torch.linalg.qr(raw)   # (576, 64) orthonormal columns
    torch.save(proj, str(out_path))
    return proj


def load_projection_matrix(path: Path) -> torch.Tensor:
    return torch.load(str(path), map_location="cpu")


# ── MediaPipe setup ───────────────────────────────────────────────────────────

BaseOptions           = mp.tasks.BaseOptions
HolisticLandmarker    = mp.tasks.vision.HolisticLandmarker
HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
VisionTaskRunningMode = mp.tasks.vision.RunningMode


def make_landmarker(model_path: Path = MODEL_PATH) -> HolisticLandmarker:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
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


# ── CNN hand encoder ──────────────────────────────────────────────────────────

def make_hand_cnn() -> tuple:
    """Return (backbone, transform) — frozen MobileNetV3-Small on CPU."""
    backbone = tv_models.mobilenet_v3_small(
        weights=tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    )
    backbone.classifier = torch.nn.Identity()
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    torch.set_num_threads(1)   # avoid thread contention between workers

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])
    return backbone, transform


def _hand_crop(image_bgr: np.ndarray, hand_landmarks) -> np.ndarray | None:
    """Crop hand region from resized BGR frame. Returns (56,56,3) BGR or None."""
    if not hand_landmarks:
        return None
    h, w = image_bgr.shape[:2]
    xs = [lm.x * w for lm in hand_landmarks]
    ys = [lm.y * h for lm in hand_landmarks]
    bw = max(xs) - min(xs)
    bh = max(ys) - min(ys)
    x0 = max(0,  int(min(xs) - bw * HAND_PADDING))
    x1 = min(w,  int(max(xs) + bw * HAND_PADDING))
    y0 = max(0,  int(min(ys) - bh * HAND_PADDING))
    y1 = min(h,  int(max(ys) + bh * HAND_PADDING))
    if x1 <= x0 or y1 <= y0:
        return None
    crop = image_bgr[y0:y1, x0:x1]
    return cv2.resize(crop, (HAND_CROP_PX, HAND_CROP_PX))


def _encode_crop(
    crop_bgr: np.ndarray | None,
    backbone,
    transform,
    proj: torch.Tensor,
) -> np.ndarray:
    """CNN + projection → 64-dim float32. Zeros if hand not visible."""
    if crop_bgr is None:
        return np.zeros(HAND_CNN_DIM, dtype=np.float32)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    t = transform(crop_rgb).unsqueeze(0)      # (1, 3, 56, 56)
    with torch.no_grad():
        feat = backbone(t).squeeze(0)          # (576,)
        if feat.ndim > 1:
            feat = feat.flatten()
    feat_np = feat.numpy()                     # (576,)
    return (feat_np @ proj.numpy()).astype(np.float32)  # (64,)


# ── Per-frame feature builder ─────────────────────────────────────────────────

def _frame_features(
    result,
    image_bgr: np.ndarray,
    backbone,
    transform,
    proj: torch.Tensor,
) -> np.ndarray | None:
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

    # Skeleton: left hand, right hand, body, face (same as v1 = 180-dim)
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

    # CNN: left hand, right hand (64-dim each)
    left_crop  = _hand_crop(image_bgr, result.left_hand_landmarks)
    right_crop = _hand_crop(image_bgr, result.right_hand_landmarks)
    features.extend(_encode_crop(left_crop,  backbone, transform, proj).tolist())
    features.extend(_encode_crop(right_crop, backbone, transform, proj).tolist())

    assert len(features) == FEATURE_DIM, f"expected {FEATURE_DIM}, got {len(features)}"
    return np.array(features, dtype=np.float32)


# ── Per-sample extraction ─────────────────────────────────────────────────────

def extract_frame_folder(
    folder: Path,
    landmarker: HolisticLandmarker,
    backbone,
    transform,
    proj: torch.Tensor,
) -> np.ndarray:
    """Read sorted PNGs → shape (T, 308). Drops frames with no pose."""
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
        feat = _frame_features(result, bgr, backbone, transform, proj)
        if feat is not None:
            frames.append(feat)

    if not frames:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return np.stack(frames)


# ── Multiprocessing worker ────────────────────────────────────────────────────

_w_landmarker = None
_w_backbone   = None
_w_transform  = None
_w_proj       = None


def _worker_init(model_path_str: str, proj_path_str: str) -> None:
    global _w_landmarker, _w_backbone, _w_transform, _w_proj
    _w_landmarker = make_landmarker(Path(model_path_str))
    _w_backbone, _w_transform = make_hand_cnn()
    _w_proj = load_projection_matrix(Path(proj_path_str))


def _process_one(task: tuple) -> dict:
    sample_id, folder_str, out_path_str, glosses, signer, skip_existing = task

    out_path = Path(out_path_str)
    folder   = Path(folder_str)

    if skip_existing and out_path.exists():
        existing = np.load(out_path_str)
        return {"status": "skipped", "id": sample_id, "n_frames": existing.shape[0],
                "glosses": glosses, "signer": signer, "file": out_path_str}

    if not folder.exists():
        return {"status": "missing", "id": sample_id}

    features = extract_frame_folder(folder, _w_landmarker, _w_backbone, _w_transform, _w_proj)
    if features.shape[0] == 0:
        return {"status": "empty", "id": sample_id}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path_str, features)
    return {"status": "ok", "id": sample_id, "n_frames": features.shape[0],
            "glosses": glosses, "signer": signer, "file": out_path_str}


# ── PHOENIX CSV parsing (unchanged from v1) ───────────────────────────────────

def _find_csv_files(phoenix_root: Path) -> dict[str, Path]:
    candidates = {
        "train": [
            "annotations/manual/PHOENIX-2014-T.train.corpus.csv",
            "annotations/manual/train.corpus.csv",
        ],
        "dev":  ["annotations/manual/PHOENIX-2014-T.dev.corpus.csv",
                 "annotations/manual/dev.corpus.csv"],
        "test": ["annotations/manual/PHOENIX-2014-T.test.corpus.csv",
                 "annotations/manual/test.corpus.csv"],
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
            sample_id  = row.get("id") or row.get("name") or ""
            if not sample_id or not folder_rel or not glosses:
                continue
            rows.append({"id": sample_id, "folder_rel": folder_rel,
                         "glosses": glosses,
                         "signer": row.get("signer") or row.get("speaker") or ""})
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


# ── Main ──────────────────────────────────────────────────────────────────────

def run(phoenix_root, output_dir, splits, skip_existing, model_path, workers):
    csv_files = _find_csv_files(phoenix_root)
    if not csv_files:
        print(f"ERROR: No annotation CSVs found under {phoenix_root}")
        sys.exit(1)

    frame_root = _find_frame_root(phoenix_root)
    if frame_root is None:
        print(f"ERROR: Cannot find frame folder under {phoenix_root}/features/")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Create / reuse projection matrix
    proj_path = output_dir / "cnn_projection.pt"
    if not proj_path.exists():
        print(f"Creating projection matrix → {proj_path}")
        make_projection_matrix(proj_path)
    else:
        print(f"Reusing projection matrix: {proj_path}")

    print(f"\nPHOENIX root : {phoenix_root}")
    print(f"Frame root   : {frame_root}")
    print(f"Output dir   : {output_dir}")
    print(f"Feature dim  : {FEATURE_DIM}  (180 skeleton + 64 left CNN + 64 right CNN)")
    print(f"Workers      : {workers}\n")

    manifest: dict[str, list[dict]] = {}
    grand_total = grand_skipped = grand_empty = grand_missing = 0

    for split in splits:
        if split not in csv_files:
            print(f"[{split}] No CSV found, skipping.")
            continue

        rows = _parse_csv(csv_files[split], split)
        print(f"[{split}] {len(rows)} samples in CSV")

        split_out = output_dir / split
        split_out.mkdir(parents=True, exist_ok=True)

        tasks = []
        for row in rows:
            safe_id  = row["id"].replace("/", "_").replace("\\", "_")
            out_path = split_out / f"{safe_id}.npy"
            folder   = frame_root / split / row["folder_rel"]
            tasks.append((row["id"], str(folder), str(out_path),
                          row["glosses"], row["signer"], skip_existing))

        split_manifest = []
        n_ok = n_skipped = n_empty = n_missing = 0

        with mp_proc.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=(str(model_path), str(proj_path)),
        ) as pool:
            for i, result in enumerate(pool.imap_unordered(_process_one, tasks, chunksize=2)):
                status = result["status"]
                if status in ("ok", "skipped"):
                    if status == "ok":
                        n_ok += 1; grand_total += 1
                    else:
                        n_skipped += 1; grand_skipped += 1
                    split_manifest.append({
                        "id":       result["id"],
                        "file":     result["file"],
                        "glosses":  result["glosses"],
                        "signer":   result["signer"],
                        "n_frames": result["n_frames"],
                    })
                elif status == "empty":
                    n_empty += 1; grand_empty += 1
                    print(f"  WARN no pose: {result['id']}")
                elif status == "missing":
                    n_missing += 1; grand_missing += 1
                    print(f"  WARN missing: {result['id']}")

                if (i + 1) % 200 == 0:
                    print(f"  [{split}] {i+1}/{len(tasks)}  ok={n_ok} skip={n_skipped} empty={n_empty}")

        manifest[split] = split_manifest
        print(f"[{split}] done — ok={n_ok} skip={n_skipped} empty={n_empty} missing={n_missing}\n")

    manifest_path = output_dir / "manifest_v2.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifest : {manifest_path}")
    print(f"\nTotal extracted : {grand_total}")
    print(f"Skipped (exist) : {grand_skipped}")
    print(f"Empty/missing   : {grand_empty + grand_missing}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    here = Path(__file__).parent
    default_output = here / "features_v2"

    parser = argparse.ArgumentParser(description="Extract PHOENIX 308-dim features (skeleton + hand CNN)")
    parser.add_argument("--phoenix-root", type=Path, required=True)
    parser.add_argument("--output-dir",   type=Path, default=default_output)
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"],
                        choices=["train", "dev", "test"])
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--workers", type=int, default=2,
                        help="Parallel workers (default 2; keep low — each worker runs CNN on CPU)")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    run(
        phoenix_root=args.phoenix_root,
        output_dir=args.output_dir,
        splits=args.splits,
        skip_existing=args.skip_existing,
        model_path=args.model,
        workers=args.workers,
    )


if __name__ == "__main__":
    mp_proc.freeze_support()
    main()
