# TSL Sign Language Recognition — Experiment Report

**Date:** 2026-07-01  
**Author:** Nguyen Ngoc Minh Xuan  
**Scope:** Baseline model comparison (BiGRU vs BiLSTM) trên TSL dataset 4 câu

---

## 1. Quá trình thực hiện

### Ngày 1 — Hiểu codebase

Điểm xuất phát là thư mục `codedemo/` — một fork của MediaPipe được điều chỉnh cho bài toán nhận diện ngôn ngữ ký hiệu. Toàn bộ pipeline gồm:

- **Frontend (browser):** Camera → MediaPipe HolisticLandmarker → 372-dim feature vector mỗi frame → gửi về backend
- **Backend (Python):** Nhận chuỗi feature → chạy model → trả về nhãn → hiển thị text tiếng Trung

Hai ngày đầu dành để đọc và chạy thử pipeline này, xác nhận từng bước hoạt động đúng (MediaPipe trích xuất landmark, backend nhận request, kết quả hiển thị trên UI).

### Ngày 2 — Khám phá và xây dựng dataset

Phát hiện trong `codedemo/training/datasets/` đã có sẵn:
- `manifest.json` — danh sách tất cả file capture với nhãn và thông tin người ký
- `captures/signer_1/` và `captures/signer_2/` — các file JSON chứa chuỗi feature 372-dim

**Vấn đề phát hiện:** Dataset ban đầu chưa được phân chia đúng — toàn bộ dữ liệu đặt vào `train`, không có `val` hay `test`. Điều này khiến không thể đánh giá model một cách khách quan.

**Những gì đã làm:**

1. **Phân tích dataset:** 4 nhãn (câu hỏi TSL), 2 người ký (signer_1 và signer_2), tổng 88 samples
2. **Gán nhãn lại split:** Phân chia `manifest.json` thành train / val / test theo nguyên tắc:
   - `signer_1`: đưa vào train (đa số) và một phần val/test
   - `signer_2`: **toàn bộ đưa vào val và test, không có trong train** — mục đích kiểm tra khả năng nhận diện người mới chưa từng thấy (cross-signer generalization)
3. **Phân tích độ lệch dataset:** Nhận ra signer_2 chỉ có data cho 1 trong 4 câu (`HOW_TO_GO_TAIPEI_101_STATION`), 3 câu còn lại không có captures của signer_2

| Nhãn | Train | Val | Test |
|------|-------|-----|------|
| CANT_EXIT_THE_STATION | 11 | 2 | 2 |
| HOW_TO_GO_TAIPEI_101_STATION | 10 | 9 | 9 |
| MY_PHONE_LOST | 20 | 5 | 5 |
| WHERE_IS_THE_RESTROOM | 11 | 2 | 2 |
| **Tổng** | **52** | **18** | **18** |

---

## 2. Thí nghiệm: BiGRU vs BiLSTM

### Setup

Cả hai model dùng cùng một bộ hyperparameter để so sánh công bằng:

| Tham số | Giá trị |
|---------|---------|
| Input | 160 frames × 372 features |
| Hidden dim | 128 |
| Layers | 2 (bidirectional) |
| Dropout | 0.3 |
| Optimizer | Adam, lr=1e-3 |
| Early stopping | patience=15 epoch |
| Max epochs | 100 |

**Điểm khác biệt duy nhất:** GRU cell vs LSTM cell.

### Kết quả

| Model | Params | Val Acc | Test Acc | Epochs |
|-------|--------|---------|----------|--------|
| **BiGRU** | 683,012 | **94.4%** | **66.7%** | 51 |
| **BiLSTM** | 910,340 | **94.4%** | **61.1%** | 41 |

---

## 3. Phân tích kết quả

### 3.1 Overfitting nghiêm trọng

Khoảng cách giữa val accuracy và test accuracy rất lớn:
- BiGRU: **94.4% → 66.7%** (chênh 27.7%)
- BiLSTM: **94.4% → 61.1%** (chênh 33.3%)

Đây là dấu hiệu **overfitting rõ ràng** — model học thuộc dữ liệu train thay vì học được pattern thật sự của ngôn ngữ ký hiệu. Nguyên nhân chính: **52 training samples là quá ít** cho model có 683K–910K tham số.

### 3.2 Per-class F1 Score

**BiGRU:**

| Nhãn | Precision | Recall | F1 | Test samples |
|------|-----------|--------|----|-------------|
| CANT_EXIT_THE_STATION | 0.667 | **1.000** | 0.800 | 2 |
| HOW_TO_GO_TAIPEI_101_STATION | **0.857** | 0.667 | 0.750 | 9 |
| MY_PHONE_LOST | 0.750 | 0.600 | 0.667 | 5 |
| WHERE_IS_THE_RESTROOM | 0.250 | 0.500 | **0.333** | 2 |

**BiLSTM:**

| Nhãn | Precision | Recall | F1 | Test samples |
|------|-----------|--------|----|-------------|
| CANT_EXIT_THE_STATION | **1.000** | **1.000** | **1.000** | 2 |
| HOW_TO_GO_TAIPEI_101_STATION | **0.857** | 0.667 | 0.750 | 9 |
| MY_PHONE_LOST | 0.500 | 0.200 | **0.286** | 5 |
| WHERE_IS_THE_RESTROOM | 0.286 | **1.000** | 0.444 | 2 |

**Giải thích các chỉ số:**
- **Precision:** Trong số những lần model nói "đây là câu X", bao nhiêu phần trăm thật sự đúng
- **Recall:** Trong số những lần thật sự là câu X, model nhận ra được bao nhiêu phần trăm
- **F1:** Trung bình hài hòa của Precision và Recall — thể hiện hiệu quả tổng thể

**Nhận xét cụ thể:**

- `WHERE_IS_THE_RESTROOM` (GRU F1=0.333): Class yếu nhất. Chỉ có 2 test samples, precision rất thấp (0.25) — model hay nhầm các câu khác thành "restroom"
- `CANT_EXIT_THE_STATION`: F1 trông cao (0.8–1.0) nhưng **chỉ có 2 test samples** → không có ý nghĩa thống kê, kết quả có thể là may mắn
- `HOW_TO_GO_TAIPEI_101_STATION` là class có dữ liệu nhiều nhất và ổn định nhất (F1=0.75 ở cả hai model) — đây cũng là class duy nhất có signer_2 trong test set, cho thấy cross-signer gap thật sự tồn tại

### 3.3 BiGRU tốt hơn BiLSTM nhẹ

BiGRU đạt test accuracy 66.7% so với 61.1% của BiLSTM, đồng thời có ít tham số hơn (683K vs 910K). Điều này phù hợp với lý thuyết: với dataset nhỏ, model đơn giản hơn thường tổng quát hóa tốt hơn. GRU là lựa chọn hợp lý hơn cho bài toán này.

---

## 4. Kết luận: Bottleneck là data, không phải model

Dù thử BiGRU hay BiLSTM, kết quả test đều ở mức 61–67% — và con số này **không thể cải thiện đáng kể** chỉ bằng cách đổi kiến trúc model. Lý do:

**Những vấn đề cốt lõi của dataset hiện tại:**

1. **Quá ít samples:** 52 train samples cho 4 class = trung bình 13 samples/class. Học máy thông thường cần tối thiểu 50–100 samples/class để bắt đầu học được pattern có ý nghĩa
2. **Chỉ có 1 người ký trong training:** Toàn bộ 52 training samples đến từ signer_1. Model chưa bao giờ thấy cách ký của người khác
3. **Test set quá nhỏ:** 18 test samples — mỗi sai/đúng thay đổi accuracy thêm 5.6%. Kết quả không ổn định thống kê
4. **Mất cân bằng class:** MY_PHONE_LOST có 20 train samples, CANT_EXIT chỉ có 11 — model thiên vị về class phổ biến hơn

### Vì sao SPOTER hay SignBERT cũng không giải quyết được vấn đề hiện tại

SPOTER (pose transformer) và SignBERT (self-supervised transformer) là những kiến trúc phức tạp hơn với nhiều tham số hơn. Với dataset 52 samples:

- Model càng lớn → overfitting càng nghiêm trọng hơn
- Transfer learning từ ASL có thể giúp một phần, nhưng ASL và TSL có cú pháp và hình thức ký khác nhau — không phải 1:1
- Kết quả vẫn sẽ thiếu ý nghĩa thống kê do test set quá nhỏ

**Tóm lại:** Thay đổi model architecture khi dataset quá nhỏ giống như thay động cơ xe khi xe đang thiếu xăng — vấn đề gốc rễ vẫn còn đó.

---

## 5. Hướng tiếp theo

### Ưu tiên cao — Thu thập thêm data

| Mục tiêu | Lý do |
|----------|-------|
| Thêm signer_2, signer_3,... captures cho cả 4 câu | Cross-signer generalization — đây là vấn đề thực tế nhất |
| Mỗi câu tối thiểu 30–50 samples/signer | Ngưỡng tối thiểu để model học pattern có ý nghĩa |
| Đa dạng điều kiện (ánh sáng, góc camera, tốc độ ký) | Robustness trong môi trường thực |

### Ưu tiên trung bình — Sau khi có đủ data

- **Data augmentation:** Làm giàu dataset bằng cách biến đổi nhẹ (flip, noise, time stretch) mà không thu thập thêm
- **Thử transfer learning từ ASL:** Dùng pretrained weights từ model ASL, fine-tune lại phần head với TSL data — có thể giảm yêu cầu số lượng samples
- **Thử SPOTER:** Khi có ≥ 100 samples/class, transformer-based approach mới có ý nghĩa để so sánh

### Ưu tiên thấp — Tối ưu model

- Tune hyperparameter (hidden size, learning rate, số layer)
- Thử regularization mạnh hơn để giảm overfitting
- Export model tốt nhất (BiGRU) sang ONNX để tích hợp vào demo

---

## 6. Transfer Learning Architecture Comparison: SPOTER vs SignBERT

### Why transfer learning helps with small TSL datasets

SPOTER trained on WLASL100 learns representations that generalize across sign languages — how hands move through space, relationships between finger joints, rhythm and tempo of gestures. These are not ASL-specific patterns; they are shared "body grammar" across all sign languages that use the same anatomy and physics. When fine-tuning on 88 TSL samples, the model does not learn from scratch — it only adjusts the final layers to distinguish the 4 specific TSL signs.

### Architecture comparison

| | SPOTER | SignBERT |
|--|--|--|
| Type | Supervised Transformer | Self-supervised BERT-style |
| Pre-training | Trained on labeled ASL data (WLASL100) | Pre-trained on large unlabeled sign video, then fine-tuned |
| Input | Skeleton landmarks (x, y) | Hand landmarks primarily |
| Transfer strategy | Train on WLASL → checkpoint → fine-tune on TSL | Pre-train self-supervised → fine-tune on task |

### Requirements for transfer learning

**SPOTER — simpler:**
- Requires labeled dataset (WLASL100 = 100 ASL words, labels available)
- Supervised training → checkpoint → fine-tune on TSL
- Pre-extracted skeleton data publicly available from the SPOTER GitHub release
- Feasible on Colab T4 in a single session (~4–5 hours)

**SignBERT — significantly more complex:**
- Phase 1: Pre-train on **large unlabeled** sign language video to learn general sign representations — requires tens of thousands of samples
- Phase 2: Fine-tune on the downstream task
- Requires a publicly available pre-trained checkpoint; if none exists, self-pretraining from scratch requires days of GPU compute
- No confirmed public checkpoint for direct use found at time of writing

### Expected results with 88 TSL samples

| | SPOTER | SignBERT |
|--|--|--|
| If checkpoint available | Good — practical and fast | Potentially better than SPOTER |
| If no checkpoint | Trainable, 4–5h on T4 | Not feasible — pre-training takes days |
| Risk level | Low | High — checkpoint unavailable, code complexity |

### Conclusion

SignBERT is theoretically more powerful due to its self-supervised pre-training phase capturing deeper sign semantics. However, with only 4 classes and 88 samples, both models are likely sufficient — the bottleneck remains data size, not model capacity. SPOTER is the practical choice: the pipeline is running today, the data is available, and the experiment is already underway. SignBERT would only be worth revisiting if SPOTER results on TSL prove insufficient after fine-tuning.

---

## 7. Tóm tắt cho báo cáo

| Mục | Nội dung |
|-----|---------|
| Pipeline | MediaPipe Holistic → 372-dim features → BiGRU/BiLSTM → 4 class TSL |
| Dataset | 88 samples, 4 câu, 2 người ký, split 52/18/18 |
| Kết quả tốt nhất | BiGRU: Val 94.4% / Test 66.7% |
| Vấn đề chính | Overfitting do thiếu data (52 train samples) |
| Bottleneck | Data, không phải model architecture |
| Bước tiếp theo | Thu thập thêm data từ nhiều người ký |


build the dataset
