# Training SOP

這份文件是給 `web/holistic-live` 收集訓練資料時使用的實務操作流程。

目前這個專案最容易成功的路線不是直接拿原始影片做端到端訓練，而是：

```text
即時相機 / 影片畫面
-> MediaPipe Holistic landmarks
-> feature sequence
-> Export Window / Export Session
-> training pipeline
```

## 先講結論

對目前的 COMPUTEX demo，預設請用：

* `Export Window`

只有在你要一次錄很多段、想保留完整 session、或要事後依 `segmentId` 拆段時，才優先用：

* `Export Session`

## `Export Window` 跟 `Export Session` 的實務差異

### `Export Window`

用途：

* 匯出最近一段已整理好的 feature window
* 適合「一個檔案 = 一個樣本 = 一個 label」
* 最適合固定句型 demo、closed-set phrase recognition

優點：

* 最容易標註
* 檔案小
* 最快進 training pipeline
* 最適合現在這個專案的 demo 路線

限制：

* 只有最近一段 window，不是完整 session
* 如果你按得太晚，尾巴可能會多一點靜止 frame

目前 repo 已調整成較適合長句收集的版本：

* `Export Window` 預設可匯出最近 `240` 幀
* 前端 rolling buffers 保留最近 `256` 幀
* training preprocess 會把長樣本 resample 到最多 `160` 幀

這組設定是用來支援大約 `8` 秒內的句子收集；實際可容納秒數仍會受相機實際 FPS 影響。

### `Export Session`

用途：

* 匯出完整 session artifact
* 包含 `raw_frames`、`normalized_frames`、`feature_frames`
* 適合事後依 `feature_frames[].segmentId` 拆成多個樣本

優點：

* 保留完整上下文
* 方便除錯 segmentation
* 適合一次收多段資料

限制：

* 標註較麻煩
* 檔案較大
* 不適合最快速的 demo 樣本收集

## 適用情境

### 情境 A：固定展示句子

例如：

* `怎麼搭到 Taipei 101 站？`
* `我的皮包不見了，怎麼辦？`
* `廁所在哪裡？`

建議：

* 每句直接當成一個 class
* 用 `Export Window`

原因：

* 不用先解決句子切分
* 不用管理多個 segment label
* 最快做出可展示結果

### 情境 B：一次錄很多段，再慢慢拆

建議：

* 用 `Export Session`

適合：

* 一次收很多次嘗試
* 想保留完整 session 供後續分析
* 想調 activity detector
* 想依 `segmentId` 分開標註

## 收集前準備

每次收資料前，先確認：

* 相機高度與角度固定
* 身體上半身、雙手、臉都在畫面中
* 背景不要太亂
* 光線穩定
* 同一批 demo 樣本盡量維持相似 framing
* `Face`、`Left hand`、`Right hand`、`Body` rectangle overlay 都能穩定顯示

如果是 demo 導向資料收集，先求穩定，不要先追求複雜場景。

## 建議 label 命名

如果你目前的展示情境是三句完整句子，建議直接用 phrase-level label：

* `HOW_TO_GO_TAIPEI_101_STATION`
* `MY_WALLET_IS_MISSING_WHAT_TO_DO`
* `WHERE_IS_THE_RESTROOM`

這樣最符合現在這個專案的最短路徑。

## SOP 1：用 `Export Window` 收集單一句子樣本

這是目前最推薦的流程。

### 操作步驟

1. 從 repo root 啟動：

```powershell
py -3.11 .\tools\holistic_live_dev_server.py
```

2. 開啟：

```text
http://localhost:8000/web/holistic-live/
```

3. 站定位，先靜止約 `0.5` 秒。
4. 做完整句子手語。
5. 做完後停住約 `0.3 ~ 0.5` 秒。
6. 立刻按 `Export Window`。
7. 存成有規則的檔名。

### 建議檔名

* `taipei101-01.json`
* `taipei101-02.json`
* `wallet-01.json`
* `restroom-01.json`

### 什麼樣本建議重做，不要留

以下情況建議直接重錄：

* 手有一半跑出畫面
* rectangle overlay 明顯不穩
* 做到一半停頓太久
* 做完後拖太久才按 `Export Window`
* 收到明顯不是你要的句子節奏

原則是：如果重做一筆只要幾秒，就不要花很多時間手修 JSON。

### 收集數量建議

先求可 demo：

* 每句先收 `20 ~ 30` 筆
* 三句總共先收 `60 ~ 90` 筆

更好的版本：

* `2 ~ 3` 位 signer
* 每位 signer 每句至少 `10 ~ 20` 筆

## SOP 2：用 `Export Session` 收集多段資料

只有在你真的需要一次錄很多段時再用這個流程。

### 操作步驟

1. 啟動 `holistic-live`。
2. 在同一個 session 中做多段手語。
3. 每段之間留短暫靜止，讓 activity detector 較容易切出 segment。
4. 完成後按 `Export Session`。
5. 儲存 session JSON。
6. 之後用 `segmentId` 做標註。

### 什麼情況適合

* 想一次錄很多段
* 想保留完整 session
* 想檢查 segmentation 是否合理
* 想把同一段 session 事後拆成多個樣本

## 標註 SOP

### `Export Window` 標註

單一 window 用 `--gloss`：

```powershell
py -3.11 -m training.tools.label_sessions --input .\tmp\exports\taipei101-01.json --signer-id signer-a --gloss HOW_TO_GO_TAIPEI_101_STATION --split train
```

```powershell
py -3.11 -m training.tools.label_sessions --input .\tmp\exports\wallet-01.json --signer-id signer-a --gloss MY_WALLET_IS_MISSING_WHAT_TO_DO --split train
```

```powershell
py -3.11 -m training.tools.label_sessions --input .\tmp\exports\restroom-01.json --signer-id signer-a --gloss WHERE_IS_THE_RESTROOM --split train
```

### `Export Session` 標註

session artifact 用 `--segment-label`：

```powershell
py -3.11 -m training.tools.label_sessions --input .\tmp\exports\session-a.json --signer-id signer-a --segment-label segment-1=HOW_TO_GO_TAIPEI_101_STATION --segment-label segment-2=MY_WALLET_IS_MISSING_WHAT_TO_DO --split train
```

## 訓練前檢查

在正式 build dataset 前，先做這些檢查：

* label 名稱一致，沒有拼字漂移
* signer id 一致
* 同一類別的動作節奏不要差太多
* 沒有明顯損壞的 JSON
* 沒有大量空白、靜止、或手離開畫面的樣本

## 從標註到模型輸出的最短流程

```powershell
py -3.11 -m training.preprocess.build_feature_dataset
py -3.11 -m training.train.train_tsl_classifier
py -3.11 -m training.eval.evaluate_tsl_classifier
py -3.11 -m training.export.export_onnx
py -3.11 .\server\tools\validate_model_artifact.py --model path\to\recognition_model.json --labels path\to\labels.txt
```

## 對目前專案的建議

如果你的目標是「最快把 COMPUTEX demo 做出來」，請遵守這個原則：

* 先用 `Export Window`
* 先把整句當成一個 class
* 先做小型 closed-set demo
* 不要先做 open-vocabulary
* 不要先做複雜句法組合

## 常見判斷

### 要不要手動修 JSON 尾巴？

原則上：

* 少量可以
* 但不要把它當主要流程

如果只是尾巴多一點靜止 frame，先不用急著修。若資料大半都明顯是無關尾段，再考慮重錄或少量修剪。

### `Export Window` 能不能保留動作？

可以。

它不是單張圖，而是時間序列 feature window，所以手勢的運動變化會保留在多幀特徵裡。

### 哪個比較好？

沒有絕對比較好，只有比較適合。

* 想快速收單一句子樣本：`Export Window`
* 想保留完整 session、事後拆段：`Export Session`
