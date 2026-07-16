"""
Explore TSL corpus: count sentences, vocabulary, and estimate dataset size.

Usage:
    py -3.11 experiments/tsl_dataset/explore_corpus.py --sample 30
    py -3.11 experiments/tsl_dataset/explore_corpus.py --all
    py -3.11 experiments/tsl_dataset/explore_corpus.py --uuids G2D1P1 G2C1
"""

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import requests

API_URL = "https://tslcorpus.moc.gov.tw/api/corpus/findCorpusDetailByUuid"
UUIDS_FILE = Path(__file__).parent / "uuids.txt"
CACHE_DIR  = Path(__file__).parent / "_api_cache"


# ── API helpers ───────────────────────────────────────────────────────────────

def fetch_data(uuid: str) -> dict:
    resp = requests.post(API_URL, json={"uuid": uuid}, timeout=15)
    resp.raise_for_status()
    return resp.json()["data"]


def get_data(uuid: str) -> dict | None:
    """Return API data for uuid, using local cache when available."""
    cache_file = CACHE_DIR / f"{uuid}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    try:
        data = fetch_data(uuid)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return data
    except Exception as e:
        print(f"    [WARN] {uuid}: API error — {e}")
        return None


# ── Per-UUID analysis ─────────────────────────────────────────────────────────

def analyze_uuid(uuid: str) -> dict | None:
    cached = (CACHE_DIR / f"{uuid}.json").exists()
    data = get_data(uuid)
    if data is None:
        return None

    sentences = []
    for seg in data.get("apiData", []):
        word_list = seg.get("wordList", [])
        if not word_list:
            continue
        words     = [w["Word"] for w in word_list]
        t1        = min(w["T1"] for w in word_list)
        t2        = max(w["T2"] for w in word_list)
        duration  = (t2 - t1) / 1000.0
        sentences.append({
            "text":     " ".join(words),
            "words":    words,
            "t1":       t1,
            "t2":       t2,
            "duration": round(duration, 2),
        })

    return {"uuid": uuid, "cached": cached, "sentences": sentences}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Explore TSL corpus statistics")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sample", type=int,    help="Random sample of N UUIDs")
    group.add_argument("--all",    action="store_true", help="Process all UUIDs")
    group.add_argument("--uuids",  nargs="+",   help="Specific UUIDs")
    args = parser.parse_args()

    all_uuids = [u.strip() for u in UUIDS_FILE.read_text().splitlines() if u.strip()]

    if args.all:
        uuids = all_uuids
    elif args.sample:
        random.seed(42)
        uuids = random.sample(all_uuids, min(args.sample, len(all_uuids)))
    else:
        uuids = args.uuids

    print(f"TSL Corpus Explorer")
    print(f"UUIDs to process : {len(uuids)} / {len(all_uuids)} total")
    print(f"API cache dir    : {CACHE_DIR}\n")

    # ── Collect ──────────────────────────────────────────────────────────────
    results        = []
    word_counter   = Counter()
    sent_counter   = Counter()
    failed         = []

    for i, uuid in enumerate(uuids):
        result = analyze_uuid(uuid)
        if result is None:
            failed.append(uuid)
            continue

        results.append(result)
        for s in result["sentences"]:
            sent_counter[s["text"]] += 1
            for w in s["words"]:
                word_counter[w] += 1

        n_sent = len(result["sentences"])
        status = "(cached)" if result["cached"] else "(fetched)"
        print(f"  [{i+1:3d}/{len(uuids)}] {uuid:12s}  {n_sent:2d} sentences  {status}")

        if not result["cached"]:
            time.sleep(0.3)  # polite delay

    if not results:
        print("\nNo data collected.")
        return

    # ── Statistics ────────────────────────────────────────────────────────────
    n               = len(results)
    total_sents     = sum(len(r["sentences"]) for r in results)
    avg_sents       = total_sents / n
    estimated_total = int(avg_sents * len(all_uuids))

    all_durations   = [s["duration"] for r in results for s in r["sentences"]]
    avg_dur         = sum(all_durations) / len(all_durations) if all_durations else 0

    print(f"\n{'='*60}")
    print(f"  CORPUS EXPLORATION SUMMARY")
    print(f"{'='*60}")
    print(f"  UUIDs processed        : {n}  (failed: {len(failed)})")
    print(f"  Total sentences found  : {total_sents}")
    print(f"  Avg sentences / video  : {avg_sents:.1f}")
    print(f"  Estimated full corpus  : ~{estimated_total} sentences ({len(all_uuids)} videos)")
    print(f"  Unique words (sample)  : {len(word_counter)}")
    print(f"  Avg sentence duration  : {avg_dur:.1f}s")
    if all_durations:
        print(f"  Duration range         : {min(all_durations):.1f}s – {max(all_durations):.1f}s")

    # Word frequency buckets
    buckets = {"1x": 0, "2-5x": 0, "6-20x": 0, "21-50x": 0, "50+x": 0}
    for c in word_counter.values():
        if   c == 1:  buckets["1x"]    += 1
        elif c <= 5:  buckets["2-5x"]  += 1
        elif c <= 20: buckets["6-20x"] += 1
        elif c <= 50: buckets["21-50x"]+= 1
        else:         buckets["50+x"]  += 1

    print(f"\n  Word frequency distribution (in sample):")
    for label, cnt in buckets.items():
        bar = "|" * min(cnt, 40)
        print(f"    {label:8s}  {cnt:4d} words  {bar}")

    print(f"\n  Top 25 most frequent words:")
    for word, count in word_counter.most_common(25):
        print(f"    {word:10s}  {count:4d}x")

    print(f"\n  Top 15 most common sentences:")
    for text, count in sent_counter.most_common(15):
        display = text if len(text) <= 45 else text[:42] + "..."
        print(f"    {count:3d}x  {display}")

    # ── Phase 1 signal ────────────────────────────────────────────────────────
    top_sent_support = [(t, c) for t, c in sent_counter.most_common(20) if c >= 2]
    print(f"\n  Phase 1 signal — sentences with ≥2 occurrences (multiple signers):")
    print(f"    {len(top_sent_support)} sentences qualify in this sample")
    if top_sent_support:
        for text, count in top_sent_support[:10]:
            display = text if len(text) <= 45 else text[:42] + "..."
            print(f"    {count:3d}x  {display}")

    # ── Save results ──────────────────────────────────────────────────────────
    out = Path(__file__).parent / "corpus_exploration.json"
    out.write_text(
        json.dumps({
            "sampled_uuids":              n,
            "total_uuids":                len(all_uuids),
            "total_sentences_in_sample":  total_sents,
            "avg_sentences_per_video":    round(avg_sents, 2),
            "estimated_total_sentences":  estimated_total,
            "unique_words_in_sample":     len(word_counter),
            "avg_duration_sec":           round(avg_dur, 2),
            "top_100_words":              word_counter.most_common(100),
            "top_50_sentences":           sent_counter.most_common(50),
            "failed_uuids":               failed,
            "results":                    results,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n  Full results saved → {out.name}")


if __name__ == "__main__":
    main()
