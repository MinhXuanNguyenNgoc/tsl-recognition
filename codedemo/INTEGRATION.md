# INTEGRATION.md — ASL POC + Fingerspelling 整合說明

**對象**:正在改原始 TSL recognition 模組的同事
**作者**:ASL POC 開發者
**目的**:讓你 merge 我加的 ASL/Fingerspelling 功能時 conflict 最少

---

## 1. 我做了什麼(一句話)

在右側欄加了 2 個新功能,跟原本 TSL(左側)平行運作、互不干擾:

1. **ASL Word POC** — 250 詞 ASL 辨識(MediaPipe Holistic + 209sontung 1DCNN+Transformer 模型,跑在 Python backend)
2. **Fingerspelling A–Z** — 單手字母拼字(MediaPipe Tasks GestureRecognizer,純前端)

兩個跑在不同 endpoint / 不同 model,**不會擋到你 TSL `/api/recognize` 的流程**。

---

## 2. 整合策略總覽

我故意把所有新東西做到 **「整段拿掉即可關閉,完全不影響 TSL」**:

| 層 | 我加的東西 | 怎麼移除 |
|---|---|---|
| Backend | `/api/recognize-asl` + `server/asl_poc/` | `tools/holistic_demo.py` 拿掉 1 行 + 刪 `server/asl_poc/` + `server/api/recognize_asl.py` |
| CSS | 新檔 `web/holistic-demo/styles_asl_ext.css` | `index.html` 刪掉那行 `<link>` |
| HTML | `<div class="main-grid__right">...</div>` 整段 | 刪這個 div(找註解 `ASL/FP MODULE BEGIN`...`END`) |
| JS | `web/holistic-live/asl_ext_module.js` + 2 個 detector 檔 | `app.js` 移除 5 行(下方詳述) |

---

## 3. 我新增/碰過哪些檔案

### ✅ 全新檔案(零衝突)

```
web/holistic-live/asl_detector.js              250 詞 ASL POC(走 /api/recognize-asl)
web/holistic-live/fingerspelling_detector.js   A-Z 字母前端推理 + 規則 disambiguation
web/holistic-live/asl_ext_module.js            包裝以上 2 個 detector 的初始化 + UI 邏輯
web/holistic-demo/styles_asl_ext.css           所有 .asl-* / .fp-* / .hint-* / .mode-banner / .alpha-* / .spell-* / .chip / .panel--dimmed / .main-grid 樣式
web/holistic-demo/assets/asl_fp/asl_finger_spelling.task    8.5MB MediaPipe Tasks model
web/holistic-demo/assets/asl_alphabet_custom.png            AI 生成手勢圖表
web/holistic-demo/assets/spell_taipei101.png                TAIPEI 101 範例圖
server/api/recognize_asl.py                    Python backend handler
server/asl_poc/                                209sontung 模型 + backbone + labels
INTEGRATION.md                                 本文件
```

### ⚠️ 我**有改但變動極小**的檔案

| 檔案 | 變動 | 你會碰到嗎? |
|---|---|---|
| `tools/holistic_demo.py` | `do_POST` 加 `if/elif` 分派 `/api/recognize-asl` (~3 行) | 你大概不會碰 routing,merge 直接接受我的版本即可 |
| `web/holistic-demo/index.html` | 加 `<link>` 載 CSS、用 `.main-grid` 把 stage-card 包成 2 欄、加整個 `.main-grid__right` 區塊、END marker | 你 TSL 區的 stage / demo_result / demo_content 都還在 `.main-grid__left` 裡面,沒動 |
| `web/holistic-demo/demo_content.js` | 在 `CONTENT_BY_RESULT` 加 `POTTY` / `CALLONPHONE` / `WHERE` pattern | 原 TSL pattern 我沒動,純 append |
| `web/holistic-demo/styles.css` | **完全沒動**(我加的全在 `styles_asl_ext.css`) | 隨便改沒事 |
| `web/holistic-live/app.js` | 約 8 行 ASL/FP 整合(import + init + onFrame + ensureFpDetector) | 詳見下方 §4 |

---

## 4. `app.js` 整合細節

我把 ASL/FP 所有邏輯(原本約 270 行)抽到 `asl_ext_module.js`,`app.js` 只保留 **5 處接點**(找這些註解就找得到):

### 4.1 Import(檔頭)

```js
// ─── ASL/FP module (POC additions) ───
import { initAslExtModule } from "./asl_ext_module.js";
```

### 4.2 state 物件加 3 個欄位

```js
const state = {
  ...
  aslDetector: null,
  fpDetector: null,
  aslExt: null,        // ← 整合 handle
  ...
};
```

### 4.3 state 物件後 init

```js
// ─── ASL/FP MODULE INIT ───
state.aslExt = initAslExtModule({ stateRef: state });
```

### 4.4 renderLoop 加 1 行(在 detectForVideo 後)

```js
const result = state.landmarker.detectForVideo(els.video, start);
state.aslExt?.onFrame(result, els.video, start);  // ASL/FP tick
```

### 4.5 handleStart 加 1 行(在 ensureLandmarker 後)

```js
await state.aslExt?.ensureFpDetector();
```

→ **要關閉 ASL/FP**:把上面 5 處刪掉就行,TSL 其他流程完全不受影響。

---

## 5. 跑起來

跟原本一樣:

```powershell
cd d:\computex-rectangle
python tools\holistic_demo.py --port 5009
```

(或你慣用的 TSL 啟動方式)

開 `http://127.0.0.1:5009/web/holistic-demo/` 會看到:
- 左:你原本的 TSL UI(camera + recognized text + 場景內容)
- 右:我加的 ASL Word + Fingerspelling + 提示卡

---

## 6. 新增套件 / 模型來源

### 6.1 ASL Word(250 詞)— Python backend

| 項目 | 來源 |
|---|---|
| **架構碼** `server/asl_poc/backbone.py` `utils.py` `landmarks_extraction.py` `config.py` | [github.com/209sontung/sign-language](https://github.com/209sontung/sign-language) — Kaggle Google ASL Signs 2023 競賽得獎方案的 fork(1DCNN + Transformer + ECA) |
| **模型權重** `server/asl_poc/models/islr-fp16-192-8-seed_all42-foldall-last.h5` | 同上 repo 內 release |
| **labels** `server/asl_poc/labels.json` | Google ASL Signs Kaggle dataset 250 classes |
| **推理 runtime** `tensorflow==2.21` + `tf-keras` | pip |

> 我已在 `requirements.txt` 加了 tensorflow / tf-keras。如果你不想引入這個依賴,把 ASL Word 整段拿掉就不需要(Fingerspelling 不需 TF)。

### 6.2 Fingerspelling A–Z — 前端純 JS

| 項目 | 來源 |
|---|---|
| **MediaPipe Tasks model** `web/holistic-demo/assets/asl_fp/asl_finger_spelling.task`(8.5MB) | [github.com/yoshan0921/asl-practice-app](https://github.com/yoshan0921/asl-practice-app) 的 `public/models/asl_finger_spelling.task`(技術引用 Kaggle ASL 競賽 @hoyso48 / @ohkawa3) |
| **MediaPipe Tasks Vision runtime** `@mediapipe/tasks-vision@latest` CDN | Google MediaPipe |
| **規則式 disambiguation** `web/holistic-live/fingerspelling_detector.js` | 自製(D↔1、K↔P、word↔letter mapping) |

### 6.3 Holistic landmark 抓取 — 前端

| 項目 | 來源 |
|---|---|
| **MediaPipe HolisticLandmarker** | 你 TSL 已經在用的 `@mediapipe/tasks-vision`(443 + 543 keypoints) |

→ ASL POC 跟 TSL **共用同一個 landmarker instance**,不重新抓鏡頭、不額外耗 CPU。

### 6.4 視覺素材

| 檔案 | 來源 |
|---|---|
| `assets/asl_alphabet_custom.png` | AI(GPT-4o image)重製手勢圖表 |
| `assets/spell_taipei101.png` | 用戶提供的 `TAIPEI101.png` 處理過 |
| `assets/asl_alphabet_gallaudet.svg`(備案) | Wikimedia Commons "Gallaudet font" |

---

## 7. 安裝(同事第一次拿到 branch 要做的事)

### 7.1 Python deps(加 ASL Word 時需要)

```powershell
cd d:\computex-rectangle
pip install -r requirements.txt
# 主要新增的是 tensorflow 2.21 + tf-keras
# 第一次跑會下載 ~600MB,記得用公司 VPN 或預先快取
```

### 7.2 不需要任何 npm install

前端 ASL/FP 都走 CDN(`@mediapipe/tasks-vision`),跟 TSL 同一條管線。

### 7.3 環境變數

`server/api/recognize_asl.py` 啟動時會自動設 `TF_USE_LEGACY_KERAS=1`(Keras 2 載 `.h5`)。
**你不用做事,但如果你在 server 啟動腳本注入別的 TF 設定,留意這個 flag 不要被覆蓋。**

### 7.4 確認模型檔有跟 branch 一起 push

```powershell
# 必須存在:
dir d:\computex-rectangle\server\asl_poc\models\islr-fp16-192-8-seed_all42-foldall-last.h5      # 50MB
dir d:\computex-rectangle\web\holistic-demo\assets\asl_fp\asl_finger_spelling.task              # 8.5MB
```

如果用 `.gitignore` 擋掉了大檔,需用 **Git LFS** 或直接從原始 repo 重抓(連結見 §6)。

---

## 8. 使用說明(demo 操作流程)

### 8.0 三大 UI 元件(右欄由上而下)

| 元件 | 功能 |
|---|---|
| **📝 Composed Output** | 雙模式合成輸出 — WORD 命中與 SPELL commit **共用同一個輸出帶**,可以串成一句話。空白顯示為 `_`。提供 ⌫ / Clear |
| **🤟 ASL Word**(縮小單行) | 顯示當前命中的詞 + 上一個詞 chip(視覺確認) |
| **🔤 Spell**(縮小單行) | 當前字母 + 上一字母 chip + 4 個按鈕(␣ / P / ⌫ / Clear) |

### 8.1 WORD MODE 手勢清單

| 手勢 | label | 功能 |
|---|---|---|
| 👋 **HELLO**(雙手揮) | hello | 一般詞 → Composed 加 "HELLO" |
| ✋ **BYE**(單手揮) | bye | 一般詞 → Composed 加 "BYE" |
| 🥤 **DRINK**(C 形貼嘴) | drink | 一般詞 |
| 👂 **LISTEN**(手杯狀貼耳) | listen | 一般詞 |
| 👉 **WHERE**(食指朝上快搖) | where | 一般詞 + 觸發**廁所場景**(左側) |
| 🚻 **RESTROOM**(T-handshape 拳搖) | potty | 觸發**廁所場景**,顯示成 RESTROOM |
| 📞 **CALL**(🤙 手貼耳)| callonphone | 觸發**失物場景** + 顯示 "My phone is lost" + QR |
| 👍 **YES**(拳頭點頭)| yes | **=空白**(Composed 加 `_`),不會寫成「YES」 |
| 🤫 **SHHH**(食指放嘴)| shhh | **切換到 SPELL MODE**,不寫入 Composed |

### 8.2 SPELL MODE 手勢清單

| 手勢 | 對應字母 |
|---|---|
| A–Z 標準 ASL 手勢 | 對應字母 |
| **P** = 倒 K(食/中指朝下,手腕在上) | P(K/Y 也都 → P,demo 為了 TAIPEI 101 做的 hack) |
| **1** = D 手型但**大拇指與中指拉開**(thumb-mid > 0.40) | 1 |
| 👍 **YES**(全身拳頭點頭) | **空白 `_`** — 信心 ≥40% 才觸發,避免誤觸 |
| 🤫 **SHHH**(食指放嘴) | 切回 WORD MODE |

**輔助按鈕**(右上角):
- **␣** — 強制插空白
- **P** — 強制輸入 P(P 比不順時的保底)
- **⌫** — 刪上一字母
- **Clear** — 清 SPELL buffer

> **切換 grace period**:從 WORD 切到 SPELL 後 **1.5 秒內 FP detector 不會啟動**,避免 SHHH 的食指殘留被當 D / 1。

### 8.3 ⭐ 推薦 Demo 流程(對齊國際展覽情境)

**Goal:** 展示「同一套鏡頭、雙模式、合成一句話」

#### 第一段:WORD 模式 — 場景觸發

1. 比 👉 **WHERE**(食指朝上快搖 2 秒)
   - 右側 ASL panel 顯示「👉 where」
   - 左側場景跳到「Where is the restroom?」(因為 demo_content 把 WHERE 也對到廁所)
   - Composed: `WHERE`
2. 比 🚻 **RESTROOM**(T 拳搖)
   - panel 顯示「🚻 restroom」(內部 label 是 potty,UI 翻譯)
   - 左側場景依然是廁所提示
   - Composed: `WHERE  RESTROOM`
3. (可選)演示「重複偵測也不會重複輸出」— 繼續握 RESTROOM 5 秒,Composed 不會多
4. **按 Composed 的 [Clear]** 清空

→ **Demo 講解:** *「同一個鏡頭、Holistic 全身辨識,250 個 ASL 詞,輸出可以即時連在一起變成『WHERE RESTROOM』兩個 token 的句子。重複比同一個詞不會疊。」*

#### 第二段:雙模式合成「WHERE TAIPEI 101」

1. 比 👉 **WHERE** → Composed: `WHERE`
2. 比 🤫 **SHHH**(食指放嘴 2 秒)
   - 模式切到 SPELL,banner 跳成「🔤 SPELL MODE」
   - **等 1.5 秒讓 grace period 過**(手放下)
3. SPELL 模式拼字:
   - **T**(直立手掌,拇指夾在食/中指之間 — 標準 ASL T)
   - **A**(拳頭,拇指貼食指側邊)
   - **I**(小指豎起)
   - **P**(K 倒過來:食指 + 中指朝下,手腕在上)
   - **E**(四指收緊扣大拇指)
   - **I**
   - 比 👍 **YES**(全身拳頭點頭) → **空白 `_`**
   - **1**(D 手型,拇指張開拉遠中指)
   - **0**(O 手型:大拇指與其他手指圍成圓)
   - **1**
4. 比 🤫 **SHHH** 切回 WORD → Composed 鎖定句子

→ **Composed 結果:** `WHERE  TAIPEI_101`

→ **Demo 講解:** *「右側拼字是 MediaPipe Tasks 8.5MB 純前端 model,推理 <5ms。每個字母停 0.6 秒會 commit。SHHH 是切換鍵,YES 是空白鍵。兩個模型輸出寫進同一個 Composed,展示了 word-level + letter-level 的混合表達能力。」*

### 8.4 教學要點(現場主持人記憶卡)

#### A. 手勢比法重點

```
WORD 模式關鍵 sign:
  WHERE  → ☝️ 食指朝上,左右快搖(像在問「哪裡?」)
  RESTROOM(potty) → 👊 拳頭(拇指夾食/中指縫露出一點),整拳左右慢搖
  HELLO  → 兩手在頭旁邊大幅揮動(單手會被當 BYE)
  DRINK  → 右手做 C 形,貼到嘴巴前面停 1 秒
  YES   → 拳頭明顯點頭(上下小幅度,持續 1 秒)
  SHHH  → 食指直立貼上嘴唇,停 2 秒(這個動作要明顯)

SPELL 模式關鍵:
  T  → 拳頭,拇指尖從食指與中指縫露出來
  A  → 拳頭,拇指**貼在食指側邊外面**
  I  → 拳頭只露小指
  P  → K 倒過來(食指 + 中指朝鏡頭斜下方,手腕在最上)
  E  → 四指縮回,指尖貼到大拇指上方
  1  → 食指豎起來,大拇指明顯往外撐(跟 D 區隔)
  0  → 大拇指與食指構成 O,其他指頭一起圍
```

#### B. 為什麼會比不出來?(現場 troubleshooting)

| 現象 | 原因 | 解法 |
|---|---|---|
| 比 SHHH 切換後字母自動跳出 D | grace period 沒過,1.5 秒內 FP detector 還是開的話會吃殘留 | 改大 `FP_GRACE_AFTER_SWITCH_MS` |
| 比一次 SHHH 跳兩次模式 | 你比太久,model 連續輸出 SHHH,release 條件沒觸發 | 把手明顯放下,等 1 秒再做下一個動作 |
| WHERE 連續出現多次 | 你比 WHERE 太久(超過 4 秒)且中間斷掉了 | 比的時間 ≤2 秒就好,2 秒夠 model 抓到 |
| 比 P 出來變空白 | 你的「倒 K」不夠倒(食指朝下角度不夠) | 手腕要在上方明顯,食指朝下,**不是水平** |
| P 還是出不來 | 模型可能輸出別的 letter | console 開 `[FP raw]` 看 top-3,如果是 X/Q/V 那就改規則 |
| 空白觸發太敏感 | yes 信心 40% 門檻太低 | 把 `displayed.confidence >= 0.40` 改大 |

#### C. 開 Console 觀察(教學用)

按 F12 → Console,你會看到:
```
[ASL raw top-3] where=78%  potty=12%  no=2%       ← WORD 模式 ASL 模型輸出
[FP raw] T=42% A=8% I=3% → T=42%                  ← SPELL 模式手部模型輸出
[ASL SCENE] triggered 'potty' (→restroom) @ 35%   ← 場景被觸發
[MODE] → spell                                     ← 模式切換
```

→ **Demo 講解:** *「兩個 model 並行運作,你看 console 隨時印出 raw 預測,前後端各自的信心都看得到。」*

### 8.5 常見問題 / 故障排除

| 症狀 | 原因 | 處理 |
|---|---|---|
| ASL panel 一直 `idle` | backend 沒接上 | 看 console `[ASL] error`,確認 `/api/recognize-asl` 200 |
| 字母拼錯 / 連續同字 | model 連續判同字母,但有 release 守門通常會擋 | 改字母前手明顯放下再比 |
| Composed 一直空白 | composed 沒接到 stateRef.fpDetector | refresh 看是否 race 導致 init 順序錯誤 |
| SHHH 切換不靈 | 信心要 ≥30%,確保動作明顯 | 食指要垂直貼嘴,停 2 秒 |
| P 比出來不穩 | demo hack K/Y → P 已開,理論上 K 或 Y handshape 都會變 P | 看 console raw,若不是 K/Y 就要看別的 letter |
| Mode banner 沒更新 | DOM 抓不到 | F5 重新整理 |

---

## 9. 已知問題 / Demo hack 清單(對齊最新版)

| Hack | 位置 | 原因 |
|---|---|---|
| `K / Y → P`(SPELL 內 demo hack) | `fingerspelling_detector.js::disambiguateLetter` | demo 只拼 TAIPEI 101,不需要真 K/Y。模型輸出 K 或 Y 一律當 P,P 100% 穩 |
| `D → 1`(thumb-mid 距離 > 0.4)| 同上 | ASL 1 跟 D 視覺幾乎一樣,模型永遠認 D,用幾何 disambig |
| **🤫 SHHH = 模式切換**(release-based) | `asl_ext_module.js` | 比一次 SHHH 切一次,要再切必須先「放下手」(top-1 變非 shhh) |
| **👍 YES = 空白**(雙模式共用) | 同上 | WORD: 直接 append " " token;SPELL: 信心 ≥40% 才插入 fp buffer(避免 P 嘗試誤觸) |
| `POTTY → 顯示成 RESTROOM` | 同上(`DISPLAY_LABEL`) | label 內部還是 potty(給 model + demo_content pattern 匹配用),只在顯示層翻譯 |
| **Composed 同詞 release 守門** | 同上 | 顯示同詞時,必須看過一幀「不是這個詞」才允許下一次 append,避免比久了重複 |
| **SPELL grace period 1.5s** | 同上 | 切到 SPELL 後 FP detector 延遲啟動,避免 SHHH 食指殘留被當 D / 1 |
| **同 label 在 lock 期內不延長 ts** | 同上 | 比一個詞 5 秒,顯示 lock 仍然 3 秒到時結束(不會被殘留 frame 推遠)|
| **Lock 過期後同 label 重新出現允許 re-engage** | 同上 | 配套的:lock 過期後同詞再現視為「手放下又回來」,可以再次顯示 |

---

## 9.5 重要可調參數 cheat sheet

| 參數 | 預設 | 在哪 | 影響 |
|---|---|---|---|
| `WINDOW_FRAMES` | 90 (3s) | `asl_detector.js` | model 看多長動作 |
| `POST_INTERVAL_MS` | 1000 | 同上 | 後端推理頻率 |
| `ASL_CONF_HIGH` | 0.10 | `asl_ext_module.js` | panel 顯示信心門檻 |
| `ASL_LOCK_DURATION_MS` | 3000 | 同上 | 預測 UI 鎖定多久 |
| `SWITCH_DEBOUNCE_MS` | 3500 | 同上 | 模式切換最小間隔(已被 release-based 取代為次要) |
| SHHH 切換信心門檻 | 0.30 | 同上(`topPred.confidence >= 0.30`)| 模式切換靈敏度 |
| SPELL 內 yes-as-space 信心 | 0.40 | 同上 | 避免 P 嘗試誤觸 |
| `FP_GRACE_AFTER_SWITCH_MS` | 1500 | 同上 | 切到 SPELL 後 FP 延遲多久啟動 |
| `STABILITY_FRAMES` | 6(~0.6s)| `fingerspelling_detector.js` | letter 必須連續穩定 N 幀 |
| `MIN_GAP_MS` | 700 | 同上 | 兩個字母 commit 最小間隔 |
| fp valid 信心 | 0.15 | 同上 | letter 過門檻才算 |

---

## 10. 我需要你幫忙確認

1. ✅ 我加的 `<link rel="stylesheet" href="./styles_asl_ext.css">` 你 merge 後保留
2. ✅ `tools/holistic_demo.py` 的 routing diff 接受(只多了 ASL endpoint,沒改 TSL)
3. ⚠️ `demo_content.js` 我加的 3 個 pattern(`POTTY|CALLONPHONE|WHERE`)若你想拿掉沒問題,反正 TSL model 不會輸出這些
4. ⚠️ 如果你的 TSL 流程**也想動 `#recognitionOverlayText`** 那個 DOM 節點,可能跟我寫進去的 `[ASL] potty` 撞到。看程式碼有個 `lastSceneTrigger` 防重複的 guard,問題不大但要知道

---

## 11. 聯絡

如果 merge 時遇到 conflict 不確定怎麼處理,或者想拿掉某個 feature,直接找我。
也可以全部 revert 不影響你 TSL — 我寫的所有東西都可以一次性拿掉。
