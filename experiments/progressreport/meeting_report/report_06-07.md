# Progress Report — 2026-07-06
**Author:** Nguyen Ngoc Minh Xuan | **Supervisor:** Sam Tsai | MiTAC Internship

---

## 1. Model Experiments — Results

| Model | Strategy | Val Acc | Test Acc | Params |
|-------|----------|---------|----------|--------|
| BiGRU | Train from scratch | 94.4% | **66.7%** | 683K |
| SPOTER | Transfer learning (ASL→TSL) | 100% | **61.1%** | ~4M |

**Takeaway:** Transfer learning performed *worse* than training from scratch.

**Why TL failed:**
- SPOTER learned ASL movement grammar — ASL and TSL use different syntax and handshapes
- Fine-tuning with only 52 samples is not enough to overwrite ASL priors with TSL patterns
- Both models overfit heavily → root cause is **data volume, not model choice**

---

## 2. Why Video-Based CSLR Doesn't Fit

State-of-the-art CSLR (CorrNet, C2SLR): raw video → CNN → GRU → word sequence.

| Criterion | Video CSLR | Our Requirement |
|-----------|-----------|-----------------|
| GPU needed | Yes (CNN per frame) | No — offline edge device |
| Pretrained weights | Available (German/ASL) | N/A if can't run |
| Edge-compatible | ✗ | ✓ Required |

**Conclusion:** Cannot simultaneously satisfy accuracy + transfer learning + edge deployment with video-based CSLR. Need a different approach.

---

## 3. Corpus Exploration — Dataset Stats

Source: `tslcorpus.moc.gov.tw` (Taiwan government TSL corpus)

| Metric | Value |
|--------|-------|
| Videos available | 342 / 404 UUIDs |
| Total sentences | **5,242** |
| Unique words | **6,085** |
| Avg sentences / video | 13.0 |
| Avg sentence duration | 3.7s |
| Duration range | 0.3s – 17.1s |

**Key finding:** Sentences do not repeat across videos → corpus is natural conversational TSL, not a phrase bank. A phrase classifier won't work. Need a **word recognizer**.

### Word Frequency Distribution

| Frequency range | # Words | Strategy |
|----------------|---------|----------|
| 50+× | **40 words** | Phase 1 training target |
| 21–49× | ~128 words | Phase 1 expansion |
| 6–20× | ~300 words | Phase 2 vocabulary |
| 1–5× | ~5,600 words | Too rare to model |

### Selected Phase 1 Vocabulary (40 words, normalized count)

Words with punctuation variants (有 / 有，/ 有。) are merged by stripping trailing punctuation.

| Word | Meaning | Count | Word | Meaning | Count |
|------|---------|-------|------|---------|-------|
| 我 | I / me | 939 | 告訴 | tell | 103 |
| 你 | you | 353 | 朋友 | friend | 94 |
| 這 | this | 321 | 我們 | we | 94 |
| 去 | go | 250 | 可以 | can | 207* |
| 他 | he | 234 | 老師 | teacher | 74 |
| 再 | again | 186 | 時間 | time | 74 |
| 工作 | work | 174 | 吃 | eat | 73 |
| 聾人 | Deaf person | 161 | 溝通 | communicate | 69 |
| 什麼 | what | 251* | 人 | person | 68 |
| 有 | have | 257* | 聽人 | hearing person | 67 |
| 想 | want / think | 141 | 最近 | recently | 67 |
| 那 | that | 127 | 棒 | great | 64+ |
| 以前 | before | 123 | 覺得 | feel / think | 63 |
| 現在 | now | 117 | 會 | can / will | 61 |
| 如果 | if | 111 | 手機 | phone | 61 |
| 自己 | oneself | 109 | 但是 | but | 59 |
| 手語 | sign language | 105 | 一樣 | same | 57 |
| 要 | need / want | 161* | 買 | buy | 56 |
| 他們 | they | 104 | 看 | look / see | 55 |
| 她 | she | 54 | 知道 | know | 54 |
| 希望 | hope | 53 | 完 | finish | 53 |
| 讀書 | study | 50 | | | |

\* Normalized: merged base form + punctuation variants (有，有。→ 有)

---

## 4. Proposed 2-Phase Plan

### Phase 1 — Isolated Word Recognizer

- Extract word clips automatically using corpus timestamps
- ~40 words × 3 speed augmentations = ~150 clips/class (vs. 52 samples before)
- Train BiGRU word classifier → output: one word per signing window
- Demo: user signs word by word → system displays and composes sentence
- **Edge-compatible:** skeleton features only, CPU-only inference


### Phase 2 — Skeleton CSLR with CTC

- Input: continuous signing (user signs full sentence)
- Model: BiGRU + CTC loss → outputs word sequence without needing frame-level labels
- Vocabulary: top 200–300 words from corpus
- Pretrain on Phase 1 word clips → fine-tune for continuous recognition
- Still skeleton-based → still edge-compatible

**What CTC (Connectionist Temporal Classification) adds:** In Phase 1, we manually clip each word — the model only sees one word at a time. In Phase 2, the signer signs a full sentence continuously and we don't tell the model where each word begins or ends. CTC is a training technique that lets the model figure out the word boundaries on its own, by learning to align a long sequence of skeleton frames to a short sequence of word labels.

**Why pretrain from Phase 1:** Phase 2 does not inherit Phase 1's 40-word vocabulary — it extends to 200–300 words, using a new output layer. Words 1–40 are re-learned in continuous context; words 41–300 are learned from sentence data for the first time. What carries over from Phase 1 is not the vocabulary, but the model's ability to read skeleton features in general. Starting from Phase 1 weights means Phase 2 does not have to relearn how signing looks from scratch — it only needs to learn word boundaries and the new words, which is more manageable with the sentence data we have.

### Summary

| | Phase 1 | Phase 2 |
|--|---------|---------|
| Input | One word at a time | Full continuous sentence |
| Output | Single word label | Word sequence |
| Model | BiGRU classifier | BiGRU + CTC |
| Data | ~150 clips × 40 words | ~5,242 corpus sentences |
| Demo | User signs word by word | User signs naturally |
| Risk | Low — proven approach | Medium — CTC convergence |

---

## 5. Skeleton-Based CSLR — Why It Fits Edge Devices

| | Video-based CSLR | Skeleton-based CSLR (our approach) |
|--|-----------------|-------------------------------------|
| Input | Raw RGB frames (pixels) | MediaPipe keypoints (x, y numbers) |
| Feature extractor | CNN (heavy, GPU needed) | None — coordinates are the features |
| Inference hardware | GPU required | Any CPU |
| Model size | Large (50–200M params) | Small (<1M params) |
| Accuracy (benchmark) | Higher | Lower (loses appearance detail) |
| Pretrained weights | Available (but GPU-only) | None publicly available |

**Our feature design (~180-dim per frame):**
- Hands: 21 keypoints × 2 (x,y) × 2 hands = **84 dims** — most important
- Body: 8 key joints = **16 dims** — context
- Face (eyebrows + mouth): ~**80 dims** — grammatically significant

**Why face matters in TSL:** Eyebrows encode question type (raised = yes/no, furrowed = WH-question). Mouth encodes morphemes. Ignoring face loses grammar information.

---

## 6. Next Steps

- [x] Corpus explored — 5,242 sentences, 6,085 unique words confirmed
- [x] 40-word vocabulary selected (50+× threshold)
- [ ] Clip collection running — 342 videos × 40 words
- [ ] Verify clip counts per label; prune labels with <30 clips
- [ ] Implement 180-dim skeleton feature extractor
- [ ] Train Phase 1 word recognizer → baseline accuracy
