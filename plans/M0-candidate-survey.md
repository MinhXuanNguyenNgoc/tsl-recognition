# M0 — Dataset Audit & Candidate Survey

**Status:** Not started

---

## Goal

Trước khi chạy bất kỳ thí nghiệm nào, cần nắm chắc hai thứ:

1. **Dataset thực sự đang ở trạng thái nào** — dữ liệu thô còn chưa label, split train/val/test chưa tồn tại, và có data của signer_2 chưa được dùng
2. **Mỗi candidate pipeline cần gì để chạy** — input format, pretrained weights có sẵn không, có thể dùng với data hiện có không

Milestone này không viết code mới, không train model. Output là **sự hiểu biết rõ ràng + quyết định về data split** mà tất cả các milestone sau đều dựa vào.

---

## Bức tranh dataset hiện tại (đã biết)

Dữ liệu tồn tại ở **hai nơi khác nhau**, có mục đích khác nhau:

### A. Raw data — `codedemo/tsl_data/`

Files export thô từ browser, chưa qua labeling pipeline. Cấu trúc:

```
tsl_data/
├── 1-Taipei101/
│   ├── signer_1/   10 files   ← đã label, đã vào manifest
│   └── signer_2/   18 files   ← CHƯA label, CHƯA vào manifest
├── 2-LostPhone/
│   └── signer_1/   30 files   ← đã label, đã vào manifest
├── 3-WC/
│   └── signer_1/   15 files   ← đã label, đã vào manifest
└── 4-ExitStation/
    └── signer_1/   15 files   ← đã label, đã vào manifest
```

**Tổng raw files: 88**. Nhưng 18 files Taipei101 signer_2 chưa được xử lý.

### B. Labeled data — `codedemo/training/datasets/`

Data đã qua labeling tool (`training.tools.label_sessions`), đã vào manifest:

| Label | Samples | Signers | Split hiện tại |
|-------|---------|---------|----------------|
| `HOW_TO_GO_TAIPEI_101_STATION` | 10 | signer_1 only | train |
| `MY_PHONE_LOST` | 30 | signer_1 | train |
| `WHERE_IS_THE_RESTROOM` | 15 | signer_1 | train |
| `CANT_EXIT_THE_STATION` | 15 | signer_1 | train |
| **Tổng** | **70** | **signer_1 only** | **100% train** |

**Vấn đề nghiêm trọng:** Toàn bộ 70 samples đều là `split=train`. Không có val, không có test. Hiện tại không thể đánh giá model một cách đáng tin cậy.

---

## Những gì cần làm trong M0

### Bước 1 — Quyết định về signer_2 Taipei101

18 files signer_2 trong `tsl_data/1-Taipei101/signer_2/` chưa được label. Đây là dữ liệu quý vì là **signer khác** — rất có giá trị cho việc test generalization.

**Câu hỏi cần trả lời:** Có label và đưa signer_2 vào pipeline không?
- Nếu có → chạy `training.tools.label_sessions` cho 18 files này → total Taipei101 tăng lên 28 samples, và có data đa signer
- Nếu không → tiếp tục với 70 samples hiện có

**Khuyến nghị:** Nên label — signer_2 data là cơ hội duy nhất test cross-signer trong dataset này.

### Bước 2 — Thiết lập train/val/test split

Hiện tại 100% là train. Cần chia lại. Constraints:
- Dataset rất nhỏ (70–88 samples tùy quyết định bước 1)
- Mỗi class phải có ít nhất 1 sample ở val và test
- Split phải **cố định** (fixed random seed) để tất cả experiments dùng chung

**Chiến lược gợi ý:**
- Dùng `signer_2` Taipei101 (nếu label) làm **val/test** riêng → test cross-signer thực sự
- Với các class chỉ có signer_1: chia stratified 70/15/15 trong nội bộ signer_1

Kết quả split cần được ghi vào file để lock lại, và **manifest.json phải cập nhật** field `split` cho từng sample.

### Bước 3 — Kiểm tra chất lượng data

Mở và spot-check vài files từ mỗi class:
- Xác nhận format: có field `dimension`, `frames`, `data`
- Xác nhận `dimension = 372`
- Ghi lại frame count range (từ tên file 3-WC và 4-ExitStation có frame count embedded, ví dụ `window-75f`)
- Flag bất kỳ file nào bất thường (< 20 frames, dimension sai)

### Bước 4 — Survey các candidate pipelines

Xem xét từng candidate, trả lời 3 câu hỏi: **có dùng được với data hiện có không, cần gì để chạy, pretrained weights có không.**

| Candidate | Vị trí | Input cần | Dùng được với 372-dim features? |
|-----------|--------|-----------|--------------------------------|
| Simple RNN (existing) | `training/train/train_tsl_classifier.py` | 372-dim sequences | Có — dùng trực tiếp |
| Sontung Conv1D+Transformer | `server/asl_poc/backbone.py` | 543 raw landmarks `[N, 543, 3]` | **Không trực tiếp** — cần adapter hoặc re-extract từ raw files |
| SPOTER | External repo (cần confirm) | Normalized landmark sequences | Cần kiểm tra — có thể dùng coordinate sub-vector (dims 0–182) |
| SignBERT | External repo (cần confirm) | Hand + body landmarks | Cần kiểm tra |

**Lưu ý về sontung model:** Để fine-tune model này trên TSL data, sẽ cần re-extract 543-landmark sequences từ raw export files trong `tsl_data/` — không dùng được feature_dataset.json hiện tại.

---

## Deliverables

1. **Quyết định về signer_2** — label hay không, lý do
2. **Fixed split** — manifest.json được cập nhật với `split` đúng cho từng sample (hoặc file `split.json` riêng)
3. **Thống kê dataset sau split** — số samples train/val/test per class
4. **Spot-check report** — dimension đúng chưa, frame range, có file bất thường không
5. **Candidate status table** — repo URL, pretrained weights có không, input format, có adapter cần không

---

## Candidate Status Table (điền trong M0)

| Candidate | Repo URL | Pretrained weights? | Input format | Adapter cần không? | Ghi chú |
|-----------|----------|--------------------|--------------|--------------------|---------|
| Simple RNN | `training/train/train_tsl_classifier.py` (local) | Không (train from scratch) | 372-dim | Không | Có thể chạy ngay |
| Sontung Conv1D+Transformer | github.com/209sontung/sign-language | Có (.h5) — cần download | 543 raw landmarks | Có — cần re-extract từ tsl_data/ | — |
| SPOTER | — | — | — | — | — |
| SignBERT | — | — | — | — | — |

---

## Dataset Audit (điền trong M0)

| Class | Files trong tsl_data | Samples trong manifest | Frame range (từ filename) |
|-------|---------------------|----------------------|--------------------------|
| HOW_TO_GO_TAIPEI_101_STATION | 28 (10 s1 + 18 s2) | 10 (s1 only) | — |
| MY_PHONE_LOST | 30 | 30 | — |
| WHERE_IS_THE_RESTROOM | 15 | 15 | 44f–75f |
| CANT_EXIT_THE_STATION | 15 | 15 | 55f–98f |

**Split sau M0 (điền sau khi quyết định):**

| Split | HOW_TO_GO | MY_PHONE | WC | EXIT | Tổng |
|-------|-----------|----------|----|------|------|
| train | — | — | — | — | — |
| val | — | — | — | — | — |
| test | — | — | — | — | — |

---

## Acceptance Criteria

- [ ] Quyết định về signer_2 Taipei101 được ghi rõ và có lý do
- [ ] manifest.json có đủ 3 splits (train/val/test), mỗi class có ít nhất 1 sample ở val và test
- [ ] Spot-check xác nhận dimension=372 cho ít nhất 1 file mỗi class
- [ ] Frame range được ghi lại; không có file bất thường
- [ ] Candidate status table điền đủ 4 candidate

---

## Effort & Dependencies

**Effort:** Nửa ngày

**Depends on:** Không có — đây là milestone đầu tiên

**Unlocks:**
- M1 (Experiment Infrastructure) — dùng split đã lock từ M0
- M2 (Simple RNN baseline) — chạy trực tiếp trên feature_dataset sau khi split xong
- M2 (Sontung fine-tuning) — cần biết có label signer_2 không, và cần re-extract landmarks
