"""
Collect TSL word-level clips from tslcorpus.moc.gov.tw.

Usage:
    py -3.11 experiments/tsl_dataset/collect_clips.py --uuids G2D1P1 G3D13P3
    py -3.11 experiments/tsl_dataset/collect_clips.py --uuid-file uuids.txt

Output structure:
    experiments/tsl_dataset/clips/<LABEL>/<UUID>_<N>.mp4
"""

import argparse
import json
import re
import time
from pathlib import Path

import av
import requests

API_URL   = "https://tslcorpus.moc.gov.tw/api/corpus/findCorpusDetailByUuid"
BASE_URL  = "https://tslcorpus.moc.gov.tw"

# Target words (Traditional Chinese) → label name
# Punctuation variants (有，有。有？) are normalized before matching — no need to list them.
TARGET_WORDS = {
    # ── Already collected ──────────────────────────────────────────────
    "我":      "SELF",
    "去":      "GO",
    "手機":    "PHONE",
    "沒辦法":  "CANT",
    "不見":    "LOST",
    "廁所":    "RESTROOM",
    "哪裡":    "WHERE",
    "在哪裡":  "WHERE",
    "出站":    "EXIT_STATION",
    "捷運站":  "MRT_STATION",
    "台北101": "TAIPEI_101",
    # ── New — 50+ occurrences in full corpus ───────────────────────────
    "你":    "YOU",
    "這":    "THIS",
    "他":    "HE",
    "她":    "SHE",
    "再":    "AGAIN",
    "那":    "THAT",
    "有":    "HAVE",
    "想":    "WANT",
    "要":    "NEED",
    "可以":  "CAN",
    "會":    "WILL",
    "看":    "LOOK",
    "吃":    "EAT",
    "買":    "BUY",
    "完":    "FINISH",
    "告訴":  "TELL",
    "知道":  "KNOW",
    "以前":  "BEFORE",
    "現在":  "NOW",
    "最近":  "RECENTLY",
    "如果":  "IF",
    "但是":  "BUT",
    "一樣":  "SAME",
    "棒":    "GREAT",
    "工作":  "WORK",
    "讀書":  "STUDY",
    "溝通":  "COMMUNICATE",
    "希望":  "HOPE",
    "覺得":  "FEEL",
    "自己":  "ONESELF",
    "朋友":  "FRIEND",
    "我們":  "WE",
    "他們":  "THEY",
    "手語":  "SIGN_LANGUAGE",
    "聾人":  "DEAF_PERSON",
    "聽人":  "HEARING_PERSON",
    "老師":  "TEACHER",
    "什麼":  "WHAT",
    "時間":  "TIME",
    "人":    "PERSON",
}

OUTPUT_DIR  = Path(__file__).parent / "clips"
VIDEO_CACHE = Path(__file__).parent / "_video_cache"
API_CACHE   = Path(__file__).parent / "_api_cache"


def normalize_word(w: str) -> str:
    """Strip trailing punctuation so 有, 有，, 有。 all match the same label."""
    return re.sub(r'[，。？！、…﹐]+$', '', w).strip()


def fetch_data(uuid: str) -> dict:
    cache_file = API_CACHE / f"{uuid}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    resp = requests.post(API_URL, json={"uuid": uuid}, timeout=15)
    resp.raise_for_status()
    data = resp.json()["data"]
    API_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def download_video(film_url: str, dest: Path) -> bool:
    url = BASE_URL + film_url
    print(f"    Downloading video...", end=" ", flush=True)
    try:
        resp = requests.get(url, stream=True, timeout=30)
        resp.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                f.write(chunk)
        print(f"OK ({dest.stat().st_size // 1024} KB)")
        return True
    except Exception as e:
        print(f"FAILED: {e}")
        return False


def cut_clip(video: Path, t1_ms: int, t2_ms: int, out: Path, speed: float = 1.0):
    t1_sec = t1_ms / 1000
    t2_sec = t2_ms / 1000

    with av.open(str(video)) as inp:
        video_stream = inp.streams.video[0]
        video_stream.thread_type = "AUTO"

        fps = float(video_stream.average_rate)
        width = video_stream.width
        height = video_stream.height

        out.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(out), "w") as outp:
            out_stream = outp.add_stream("libx264", rate=video_stream.average_rate)
            out_stream.width = width
            out_stream.height = height
            out_stream.pix_fmt = "yuv420p"
            out_stream.options = {"crf": "23", "preset": "fast"}

            # Add padding: 200ms each side
            pad_before = 0.200
            pad_after = 0.200
            clip_start = max(0.0, t1_sec - pad_before)
            clip_end = t2_sec + pad_after

            inp.seek(max(0, int((clip_start - 0.5) * 1_000_000)))

            output_pts = 0
            for frame in inp.decode(video_stream):
                frame_time = float(frame.pts * video_stream.time_base)
                if frame_time < clip_start:
                    continue
                if frame_time >= clip_end:
                    break
                frame = frame.reformat(format="yuv420p")
                frame.pts = output_pts
                output_pts += 1
                for packet in out_stream.encode(frame):
                    outp.mux(packet)

            for packet in out_stream.encode():
                outp.mux(packet)


def process_uuid(uuid: str, speeds: list[float]) -> int:
    print(f"\n[{uuid}] Fetching annotation...")
    try:
        data = fetch_data(uuid)
    except Exception as e:
        print(f"  API error: {e}")
        return 0

    # Collect all matching words across all segments
    matches = []
    for segment in data.get("apiData", []):
        for entry in segment.get("wordList", []):
            raw  = entry["Word"]
            word = normalize_word(raw)
            if word in TARGET_WORDS:
                matches.append({
                    "word":  word,
                    "label": TARGET_WORDS[word],
                    "t1":    entry["T1"],
                    "t2":    entry["T2"],
                })

    if not matches:
        print(f"  No target words found.")
        return 0

    print(f"  Found {len(matches)} target word(s): {[m['word'] for m in matches]}")

    # Download video (cache locally)
    video_path = VIDEO_CACHE / f"{uuid}.mp4"
    if not video_path.exists():
        if not download_video(data["film_url"], video_path):
            return 0
    else:
        print(f"    Video already cached.")

    # Cut clips
    count = 0
    for match in matches:
        label_dir = OUTPUT_DIR / match["label"]
        label_dir.mkdir(parents=True, exist_ok=True)

        for speed in speeds:
            speed_tag = f"x{str(speed).replace('.', '')}"
            existing = list(label_dir.glob(f"{uuid}_*_{speed_tag}.mp4"))
            idx = len(existing)
            out_path = label_dir / f"{uuid}_{idx:03d}_{speed_tag}.mp4"

            try:
                cut_clip(video_path, match["t1"], match["t2"], out_path, speed)
                print(f"    → {match['word']} ({match['label']}) {speed}x: {out_path.name}")
                count += 1
            except Exception as e:
                print(f"    ffmpeg error for {match['word']}: {e}")

    return count


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Collect TSL word clips from corpus")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--uuids", nargs="+", help="List of video UUIDs")
    group.add_argument("--uuid-file", type=Path, help="Text file with one UUID per line")
    parser.add_argument(
        "--speeds", nargs="+", type=float, default=[0.75, 0.85, 1.0],
        help="Playback speeds for augmentation (default: 0.75 1.0 1.25)"
    )
    args = parser.parse_args()

    if args.uuid_file:
        uuids = [u.strip() for u in args.uuid_file.read_text().splitlines() if u.strip()]
    else:
        uuids = args.uuids

    print(f"Target words: {list(TARGET_WORDS.keys())}")
    print(f"Speed augmentation: {args.speeds}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Processing {len(uuids)} UUID(s)...")

    total = 0
    for uuid in uuids:
        total += process_uuid(uuid, args.speeds)
        time.sleep(0.5)  # polite delay

    print(f"\nDone. Total clips saved: {total}")

    # Summary per label
    print("\nClips per label:")
    if OUTPUT_DIR.exists():
        for label_dir in sorted(OUTPUT_DIR.iterdir()):
            if label_dir.is_dir():
                n = len(list(label_dir.glob("*.mp4")))
                print(f"  {label_dir.name}: {n}")


if __name__ == "__main__":
    main()
