# Giải thích cấu trúc `codedemo/`

> Tài liệu này giải thích những gì thực sự nằm trong folder `codedemo/` —
> bao gồm nguồn gốc của từng phần, vai trò của nó, và mối quan hệ giữa chúng.

---

## Tổng quan: có 5 thứ khác nhau trộn lẫn trong `codedemo/`

| # | Phần | Vị trí | Nguồn gốc | Vai trò |
|---|------|---------|-----------|---------|
| 1 | Google MediaPipe framework | `mediapipe/`, `third_party/` | Fork từ Google | Nền tảng C++ + WASM, cung cấp landmark model |
| 2 | Model của sontung (ASL) | `server/asl_poc/` | Clone từ GitHub (Kaggle competition) | Conv1D+Transformer, 250 ASL class |
| 3 | TSL training pipeline | `training/` | Tự viết cho project này | Simple RNN (NumPy), train model TSL |
| 4 | Web frontend | `web/holistic-live/` | Tự viết | Browser app, extract 372-dim features |
| 5 | Backend server | `server/api/`, `server/services/` | Tự viết | Hai endpoint inference riêng biệt |

---

## Bản đồ thư mục

```
codedemo/
├── mediapipe/              → Google MediaPipe C++ framework (fork nguyên xi)
├── third_party/            → Dependencies của Bazel (đừng đụng)
│
├── server/
│   ├── asl_poc/            → [Model Sontung] Conv1D+Transformer, 250 ASL class
│   │   ├── backbone.py         → định nghĩa kiến trúc model
│   │   ├── config.py           → cấu hình (543 landmarks, 250 class, MAX_LEN=384)
│   │   ├── landmarks_extraction.py → extract landmarks từ webcam (dùng mediapipe cũ)
│   │   ├── utils.py            → Preprocess layer
│   │   └── labels.json         → 250 từ ASL (TV, airplane, cat, dog, ...)
│   │
│   ├── api/
│   │   ├── recognize.py        → endpoint TSL pipeline → POST /recognize
│   │   ├── recognize_asl.py    → endpoint sontung model → POST /recognize_asl
│   │   └── schemas.py          → request/response schemas cho /recognize
│   │
│   └── services/           → service layer cho TSL pipeline (/recognize)
│       ├── stub_inference_service.py   → mock response (không cần model)
│       ├── model_inference_service.py  → load và chạy model TSL thật
│       ├── gloss_decoder.py            → convert frame logits → gloss token
│       ├── language_service.py         → gloss → text tiếng Trung
│       └── service_factory.py          → chọn stub hay model theo env var
│
├── training/               → [TSL Pipeline] simple RNN, 372-dim input
│   ├── config.py               → FEATURE_DIM=372, max_frames=160, hidden_size=48
│   ├── datasets/
│   │   └── manifest.json       → danh sách tất cả samples TSL đã thu thập
│   ├── artifacts/
│   │   ├── feature_dataset.json → output của bước preprocess
│   │   └── labels.txt           → danh sách class labels
│   ├── preprocess/build_feature_dataset.py → đọc manifest → tạo feature_dataset.json
│   ├── train/train_tsl_classifier.py   → train simple RNN → model_artifact.json
│   ├── eval/evaluate_tsl_classifier.py → đánh giá model
│   ├── export/export_onnx.py           → export sang ONNX (optional)
│   └── tools/label_sessions.py         → gán nhãn cho file export từ browser
│
└── web/
    ├── holistic-live/      → Web app chính (cái đang dùng)
    │   ├── app.js              → orchestrator tổng
    │   ├── camera.js           → webcam capture
    │   ├── inference.js        → chạy MediaPipe HolisticLandmarker (WASM)
    │   ├── feature_pipeline.js → extract 372-dim feature vector / frame
    │   ├── normalization.js    → chuẩn hóa tọa độ theo người ký
    │   ├── activity_detector.js → phát hiện đang ký tay hay đứng yên
    │   ├── recognition_client.js → gửi feature window lên POST /recognize
    │   └── ring_buffer.js      → rolling buffer 256 frames
    │
    └── holistic-demo/      → Phiên bản demo cũ hơn, đơn giản hơn (ít dùng)
```

---

## Chi tiết từng phần

---

### Phần 1 — Google MediaPipe (framework gốc)

**Vị trí:** `mediapipe/`, `third_party/`, `WORKSPACE`, `.bazelrc`, `BUILD.bazel`

Đây là toàn bộ source code của Google MediaPipe được fork nguyên xi. Nặng và phức tạp vì là C++ framework với Bazel build system.

**Bạn không cần đụng vào phần này.** Vai trò duy nhất:
- Cung cấp file model `mediapipe/models/holistic_landmarker.task` (~14 MB) cho landmark detection
- Cung cấp WASM package chạy trong browser

---

### Phần 2 — Model của sontung (ASL, 250 class)

**Vị trí:** `server/asl_poc/`  
**Nguồn gốc:** `github.com/209sontung/sign-language` (Kaggle: Google ASL Signs 2023)

#### Kiến trúc model

**QUAN TRỌNG: Đây KHÔNG phải GRU.** Đây là kiến trúc **Conv1D + Transformer** (hybrid):

```
Input: [N_frames, 543, 3]   ← 543 điểm landmark THÔI từ MediaPipe cũ
       ↓ Preprocess (chọn subset: môi + tay + mũi + mắt)
       ↓ Dense stem (192 channels)
       ↓ 3× Conv1DBlock (CausalDWConv + ECA Channel Attention)
       ↓ TransformerBlock (Multi-Head Self-Attention)
       ↓ 3× Conv1DBlock + TransformerBlock
       ↓ GlobalAveragePooling → LateDropout(0.8) → Dense(250)
Output: xác suất 250 từ ASL
```

#### Điểm khác biệt so với TSL pipeline

| | Sontung model | TSL pipeline |
|-|---------------|--------------|
| **Input** | 543 raw landmarks (x,y,z) | 372-dim feature vector |
| **Framework** | TensorFlow/Keras | Pure NumPy |
| **Weights** | `.h5` file (phải download) | JSON file (export từ training) |
| **Classes** | 250 ASL words | N TSL phrases |
| **Endpoint** | `/recognize_asl` | `/recognize` |

#### Labels (250 ASL words)

TV, after, airplane, all, alligator, animal, ..., yesterday, yourself, yucky, zebra, zipper

**Weights file** phải download riêng: `server/asl_poc/models/islr-fp16-192-8-seed_all42-foldall-last.h5`

---

### Phần 3 — TSL Training Pipeline

**Vị trí:** `training/`

Pipeline hoàn chỉnh để train model TSL, được viết riêng cho project này.

#### Kiến trúc model

**QUAN TRỌNG: Code gọi là "RNN classifier" nhưng thực ra là simple vanilla RNN (Elman RNN), KHÔNG phải GRU hay LSTM.** Được implement bằng pure NumPy — không cần TensorFlow hay PyTorch:

```python
# Vanilla RNN — chỉ có 1 gate đơn giản (tanh), không có gating mechanism của GRU
hidden = np.tanh(batch[:, step, :] @ input_weights
                 + hidden @ hidden_weights
                 + hidden_bias)
```

Trick bù đắp: dùng `temporal_summary_mode="last_mean_max"` — concat hidden state cuối + mean + max của toàn sequence → vector 3× hidden_size → Dense output.

#### Cấu hình mặc định (`training/config.py`)

```
feature_dimension = 372
max_frames        = 160        (resample mỗi sequence về 160 frames)
hidden_size       = 48
epochs            = 220
learning_rate     = 0.15
l2                = 1e-4
```

#### Luồng training (theo thứ tự)

```
1. Thu thập data bằng browser → Export Window → file JSON
2. Label: py -3.11 -m training.tools.label_sessions
3. Preprocess: py -3.11 -m training.preprocess.build_feature_dataset
          → tạo training/artifacts/feature_dataset.json
4. Train: py -3.11 -m training.train.train_tsl_classifier
          → tạo training/artifacts/model/model_artifact.json
5. Evaluate: py -3.11 -m training.eval.evaluate_tsl_classifier
6. Export: py -3.11 -m training.export.export_onnx
7. Validate: py -3.11 server/tools/validate_model_artifact.py
```

#### Dataset hiện tại (`training/datasets/manifest.json`)

Tất cả samples đều là `signer_1`. Có 4 labels:

| Label | Ký hiệu trong manifest |
|-------|----------------------|
| `HOW_TO_GO_TAIPEI_101_STATION` | signer-1-1-Taipei101_... |
| `MY_PHONE_LOST` | signer-1-2_LostPhone... |
| `WHERE_IS_THE_RESTROOM` | (trong manifest) |
| `CANT_EXIT_THE_STATION` | (trong manifest) |

---

### Phần 4 — Web Frontend (`web/holistic-live/`)

Browser app chạy MediaPipe Holistic WASM, không cần build bước nào, chỉ cần serve static file.

#### Feature vector 372-dim (tính toán trong `feature_pipeline.js`)

```
Thành phần                          Công thức           Dims
─────────────────────────────────────────────────────────────
Pose (9 joints upper body)         9 × (x,y,z)          27
Left hand                         21 × (x,y,z)          63
Right hand                        21 × (x,y,z)          63
Face subset                       10 × (x,y,z)          30
Spatial distances                 6 khoảng cách          6
  (wrist-wrist, wrist-nose,
   hand-nose × 2, scale)
Pose velocity                      9 × (Δx,Δy,Δz)       27
Left hand velocity                21 × (Δx,Δy,Δz)       63
Right hand velocity               21 × (Δx,Δy,Δz)       63
Face velocity                     10 × (Δx,Δy,Δz)       30
─────────────────────────────────────────────────────────────
Tổng                                                    372
```

Velocity = hiệu tọa độ frame hiện tại trừ frame trước (motion information).

---

### Phần 5 — Backend Server

**Vị trí:** `server/`

#### Hai endpoint riêng biệt, KHÔNG liên quan nhau

```
POST /recognize
    ← request: { features: [...], frames: N, dimension: 372 }
    → server/api/recognize.py
    → server/services/service_factory.py
        ├── HOLISTIC_RECOGNIZER_MODE=stub  → stub_inference_service.py (mock)
        └── HOLISTIC_RECOGNIZER_MODE=model → model_inference_service.py (TSL RNN)
    → server/services/gloss_decoder.py     (logits → gloss)
    → server/services/language_service.py  (gloss → tiếng Trung)

POST /recognize_asl
    ← request: { landmarks: [[[x,y,z]×543]×N], top_k: 3 }
    → server/api/recognize_asl.py
    → server/asl_poc/backbone.py (TFLiteModel, sontung 250-class ASL)
```

#### Env vars để bật model thật cho TSL pipeline

```powershell
$env:HOLISTIC_RECOGNIZER_MODE = "model"
$env:HOLISTIC_MODEL_PATH      = "path\to\model_artifact.json"
$env:HOLISTIC_LABELS_PATH     = "path\to\labels.txt"
py -3.11 .\tools\holistic_live_dev_server.py
```

---

## Điều quan trọng cần nhớ khi làm việc

### 1. Model TSL hiện tại là simple RNN, không phải BiGRU

Tài liệu cũ và plan gọi nó là "BiGRU" nhưng **sai**. Đây là simple vanilla RNN implement bằng NumPy. GRU có gating mechanism (reset gate + update gate), cái này không có.

Hệ quả: nếu muốn so sánh "train từ đầu" vs "transfer learning", candidate baseline phải gọi đúng tên là **simple RNN**, không phải GRU.

### 2. Sontung model và TSL pipeline dùng input format khác nhau

| | Input | Format |
|-|-------|--------|
| Sontung | 543 raw landmarks từ MediaPipe cũ | `[N, 543, 3]` |
| TSL pipeline | 372-dim feature vector đã xử lý | `[N, 372]` (flattened) |

Muốn dùng sontung model với `tsl_data/` sẽ cần **adapter hoặc re-extract từ video gốc** — không thể dùng trực tiếp file JSON 372-dim có sẵn.

### 3. `tsl_data/` vs `training/datasets/`

Hiện tại trong manifest chỉ có 1 signer (`signer_1`). Dataset `tsl_data/` được đề cập trong plan là dataset đầy đủ hơn (2 signer cho Taipei101). Cần xác nhận lại vị trí thực tế của `tsl_data/`.

### 4. `web/holistic-demo/` là phiên bản cũ

`web/holistic-live/` là cái đang được phát triển (branch `rectangle`). `web/holistic-demo/` là phiên bản demo đơn giản hơn, ít tính năng hơn. Khi làm việc, focus vào `holistic-live`.

---

*File này được tạo dựa trên đọc source code trực tiếp ngày 2026-06-30.*
