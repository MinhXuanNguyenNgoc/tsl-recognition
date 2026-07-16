# ASL + TSL 國際展覽 Demo 計畫

**目標**:把現有 `computex-rectangle` (TSL-only, 2 詞) 升級成**國際展覽級 demo**
**主推**:**ASL 250 詞**(美式手語為主)
**加分**:**TSL** 並列顯示(台灣手語,在現有 2 詞基礎上擴 30-50 詞)
**時程**:1.5 個月內可上線(展覽前)
**預算**:0 額外硬體 / 0 額外 license(所有 component MIT 或 Apache 2.0)

---

## 1. 結論先講(給高層的 30 秒版本)

我們可以**不花錢、不買新硬體、不訓練新模型**,在 4-6 週內把現有手語 demo 從「2 個 TSL 詞」擴成:

| 層次 | 詞彙量 | 來源 |
|---|---|---|
| 字母 A-Z | 26 個 | Google ASL Fingerspelling 2023 解法 |
| ASL 詞 | **250 個** | [209sontung/sign-language](https://github.com/209sontung/sign-language) MIT, pretrained |
| TSL 詞 | **2-50 個** | 現有 + 自己擴 |

UI 一頁三欄並排:**字母 / ASL 詞 / TSL 詞**,觀眾走進攤位 5 秒就懂在看什麼。

---

## 2. 為什麼選 209sontung(我們評估的對手)

| Repo | 優 | 缺 | 結論 |
|---|---|---|---|
| **209sontung/sign-language** ⭐ | MIT、預訓 250 詞、Transformer、CPU 即時 30+ FPS、Kaggle 競賽級架構 | TensorFlow stack(我們現在用 ONNX/JSON-RNN)、文件較少 | **採用** |
| [WLASL (dxli94)](https://github.com/dxli94/WLASL) | 2000 詞 benchmark、學術權威 | **C-UDA license 禁商用**、需另下載 model、需 GPU | 不採 — 商用 license 卡 |
| [sign-language-translator](https://github.com/sign-language-translator/sign-language-translator) | 完整框架 / 雙向(文 → 手語也支援) | **沒 ASL pretrained model**,只有 PSL rule-based | 不採 — 不是 ready solution |
| [Tachionstrahl/SignLanguageRecognition](https://github.com/Tachionstrahl/SignLanguageRecognition) | 真實 production-grade(德國 DGS) | 不是 ASL | 參考架構不採模型 |
| Microsoft MS-ASL | 1000 詞、Microsoft 背書 | 只是 dataset,模型要自己訓 | 第二期擴充用 |

**決定**:首期用 209sontung 250 詞 + 字母 26 個 + 現有 TSL = **共 276 個動作**可辨識,**MIT/Apache 全 OK**。

---

## 3. 技術整合方案

### 3.1 現有架構(沿用)
```
Browser (web/holistic-demo/)
  ├─ Camera → MediaPipe Holistic (JS, WASM)
  ├─ 372-dim feature → 160 frame buffer
  └─ POST /api/recognize → backend

Python Backend (tools/holistic_demo.py)
  └─ server/api/recognize.py → JSON-RNN classifier (現有 2 TSL 詞模型)
```

### 3.2 升級後架構
```
Browser (同個 UI,加分頁切換)
  ├─ Tab A: ASL 字母 A-Z          → /api/recognize-fingerspelling
  ├─ Tab B: ASL 詞 (250)          → /api/recognize-asl
  └─ Tab C: TSL 詞 (現有 + 擴)    → /api/recognize-tsl  (現有)

Python Backend (加 2 個推論端點)
  ├─ /api/recognize-asl       → 209sontung 250 詞 model (7.5MB H5)
  ├─ /api/recognize-tsl       → 現有 JSON-RNN 模型
  └─ /api/recognize-fingerspelling → Google ASL FS solution
```

**關鍵簡化**:**完全不動 browser MediaPipe 部分**(它本來就抓 543 landmarks),只在 backend 切換 model 路由。

### 3.3 工程估時

| Task | 時數 | 風險 |
|---|---|---|
| 1. 把 209sontung backbone.py + model 包進我們 backend | 2 天 | 低 |
| 2. 寫 feature adapter (現有 372-dim ↔ 209sontung 1524-dim) | 2 天 | 中 — 需確認 landmark index 對應 |
| 3. UI 加 3-tab 切換 | 1 天 | 低 |
| 4. 加 fingerspelling 模型(Google ASL FS solution) | 3 天 | 中 — 需找預訓 model 或自訓 |
| 5. TSL 擴 2 → 30 詞 (錄資料 + 訓練) | 5-10 天 | 中 — 看自願者人力 |
| 6. UI polish + 觀眾互動引導 | 2 天 | 低 |
| **總計** | **15-20 工作天 (3-4 週)** | |

---

## 4. 展覽 demo 流程設計(5 分鐘 / 觀眾)

```
[第 0 分鐘] 觀眾走進攤位,看到 3 欄並排的螢幕
            「Letters | ASL Words | TSL Words」
            標題大字幕: "We Decode Sign Language in 3 Levels"

[第 1 分鐘] 引導者: "請比 A 字母"
            觀眾舉手比 A → Letters 欄即時亮 "A"

[第 2 分鐘] 引導者: "現在試試 HELLO"
            觀眾揮手 → ASL Words 欄亮 "hello"

[第 3 分鐘] 加碼: "想看台灣怎麼比嗎? 我們比 HELLO"
            示範人員比 TSL → TSL Words 欄亮 "HELLO (TSL)"
            觀眾比較 ASL 與 TSL 差異 → 對話開始

[第 4 分鐘] 進階: 比「Thank you」「Please」等常用詞
            連續詞辨識 → UI 累積成短句

[第 5 分鐘] 結尾: 名片 / QR 碼 → 看更多 demo
```

**觀眾帶走的印象**:「他們做的不是手語拍照,是即時翻譯;不只英文還支援台灣本地語言。」

---

## 5. 風險與緩解

| 風險 | 緩解 |
|---|---|
| 209sontung model 用 TF 與我們現有 ONNX/JSON-RNN 不同 stack | TF + ONNX 共存 (Python 內存兩個 runtime),不衝突 |
| 250 ASL 詞但展覽不可能全測 | 預先選 20-30 個「視覺戲劇性高」的(hello, dance, jump, ...)做主示範 |
| 觀眾比手語不標準 → 辨識率低 | UI 顯示 top-3 候選 + confidence,展示「系統在思考」也是 demo 賣點 |
| TSL 詞擴充慢(需錄資料) | 第一期只擴 5-10 個常用詞,後續持續擴 |
| 展覽現場光線/背景複雜 | 預先在攤位實際燈光下測試,調 MediaPipe confidence threshold |
| 公網暴露被惡用 | 一律 LAN-only,不開 public IP(展覽伺服器原則) |

---

## 6. 對比競品 / 商業 SaaS

| 商業競品 | 我們 |
|---|---|
| **SignAll**(美國 ASL SaaS) | 同樣 ASL 詞庫 + **on-premise**(資料不出公司)+ **跨語言**(ASL+TSL) |
| **SLAIT**(ASL 即時 API) | 同樣即時 + **整個 pipeline 開源 license**(展覽現場可給客戶看 source code) |
| **Google Sign Language**(research) | 同等技術 stack(MediaPipe + Transformer)+ **沒 Google 帳號綁定** |

**差異化賣點**:on-prem 部署 + 跨語系 + open architecture + 可 customize 客戶語言。

---

## 7. 建議下一步(本週)

1. **POC 整合**:把 209sontung model 接到 backend,跑通 ASL 250 詞辨識(2 天)
2. **真機測試**:在會議室拍 10 個展覽現場可能比的手勢,看辨識率
3. **UI mock**:3-tab 切換的 wireframe 給設計確認(0.5 天)
4. **TSL 詞挑選 + 錄影**:列 30 個目標詞,排錄資料時程(0.5 天)

---

## 8. 參考資源

- 209sontung repo: https://github.com/209sontung/sign-language
- Google ASL Signs 2023 Kaggle: https://www.kaggle.com/competitions/asl-signs
- Google ASL Fingerspelling 2023 Kaggle: https://www.kaggle.com/competitions/asl-fingerspelling
- WLASL benchmark(學術對照): https://github.com/dxli94/WLASL
- 現有 TSL stack: `d:/computex-rectangle/` (`CLAUDE.md` + `DEMO_GUIDE_528.md`)
