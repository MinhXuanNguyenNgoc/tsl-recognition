# Meeting Notes — Sam Tsai | 2026-07-06

---

## What We Tried (Done)

- **BiGRU from scratch** → 66.7% test accuracy
- **SPOTER + transfer learning from ASL** → 61.1% test accuracy
- Transfer learning did NOT help
- **Root cause: 52 training samples is too few — bottleneck is data, not architecture**
- Switching model won't fix this. More data is the only path forward.

---

## Why CSLR (as researched) Doesn't Fit

- Wrote full CSLR feasibility report (`report_cslr_feasibility.pdf`)
- State-of-the-art CSLR (CorrNet, C2SLR) achieves ~80% word accuracy on German SLR
- **But:** these models run on raw RGB video → need GPU → **not compatible with edge kiosk**
- Skeleton-based CSLR is edge-compatible but has **no pretrained weights** → no TL benefit
- Cannot simultaneously satisfy: high accuracy + transfer learning + offline edge device

---

## What We Have: TSL Government Corpus

- **342 videos downloaded** from `tslcorpus.moc.gov.tw`
- API provides word-level timestamps for every sentence in every video
- Full corpus exploration run today → results:

| Metric | Value |
|--------|-------|
| Total sentences (all 404 videos) | **5,242** |
| Avg sentences / video | 13.0 |
| Unique vocabulary | **6,085** words |
| Avg sentence duration | 3.7s |

- Content: natural conversational TSL (4 signer groups G1–G4)
- Sentences do NOT repeat → proper CSLR-style corpus, not a phrase bank
- **47 words appear 50+ times** → reliable core vocabulary for Phase 1
- **171 words appear 21+ times** → broader Phase 1 vocabulary coverage

---

## Proposed 2-Phase Plan

### Phase 1 — Word Recognizer (1–2 weeks)
- Corpus has word-level timestamps → extract clips per word automatically
- 43 words with 50+ occurrences → reliable training signal
- Train lightweight BiGRU word recognizer on this core vocabulary
- **Demo:** user signs words → system recognizes and displays
- Edge-compatible: skeleton features, runs on any hardware
- Already have clips for: 我(SELF), 去(GO), 手機(PHONE)

**Demo sentences composable from 50+ frequency words:**

| # | Sentence | Meaning |
|---|----------|---------|
| 1 | 我 去 工作 | I go to work |
| 2 | 你 去 工作？ | Do you work? |
| 3 | 我 想 吃 | I want to eat |
| 4 | 你 想 去 吃？ | Do you want to go eat? |
| 5 | 我 買 手機 | I bought a phone |
| 6 | 你 有 手機？ | Do you have a phone? |
| 7 | 我 告訴 你 | I'll tell you |
| 8 | 朋友 告訴 我 | My friend told me |
| 9 | 聾人 手語 溝通 | Deaf people communicate in sign language |
| 10 | 你 會 手語？ | Can you sign? |
| 11 | 我 覺得 手語 棒 | I think sign language is great |
| 12 | 以前 工作，現在 讀書 | Before I worked, now I study |
| 13 | 我 希望 你 可以 去 | I hope you can go |
| 14 | 老師 告訴 我們 | The teacher told us |

Note: corpus vocabulary is Deaf community life — not transit/banking. For domain-specific deployment, additional targeted data collection is needed. For research demo, this vocabulary is authentic and meaningful.

### Phase 2 — Skeleton CSLR with CTC (3–5 weeks)
- Use all ~4,800 corpus sentences
- BiGRU + CTC loss → model outputs word sequence, not a fixed label
- Filter vocabulary to top 200–300 words
- **Demo:** continuous signing → system transcribes sentence
- Still edge-compatible: no raw video, no CNN backbone needed

---

## Feature Design

Moving away from 372-dim (browser pipeline artifact) to ~180-dim purpose-built for TSL:
- Hands: 21 × 2 keypoints (x, y) = 84 dims — most critical
- Body: 8 key joints = 16 dims — context
- Face: eyebrows + mouth = ~80 dims — grammatically important in TSL
- Lightweight, fast, runs in browser and on edge device

---

## Question

1. **Direction confirmation:** Phase 1 (word recognizer) → Phase 2 (CSLR) — OK to proceed?
2. **Vocabulary scope:** Focus on daily public-space vocabulary (transit, banking) or general TSL?

---

## One-Line Summary

> *"We have ~4,800 annotated TSL sentences from the government corpus. We propose building a word recognizer first (demo in 1–2 weeks), then scaling to continuous sentence recognition — both running lightweight on edge hardware without a GPU."*
