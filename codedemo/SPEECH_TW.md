# TSL 辨識技術分享講稿

## 標題

以 MediaPipe Holistic 為基礎的台灣手語辨識：從早期原型到 Edge AI 潛力

## 15 分鐘講稿

大家好。

今天我想簡要介紹我們的台灣手語，也就是 TSL，辨識原型：它想解決什麼問題、它是怎麼建構的、我們目前觀察到哪些挑戰，以及為什麼我們認為 Edge AI 硬體讓這個方向很有潛力。

我想先講一個最重要的觀念：

TSL 辨識不只是手部追蹤。

如果我們只追蹤單手，再把幾個手勢分類，其實並沒有真正解決問題。真實的手語依賴雙手、時間上的動作變化、身體姿態、頭部動作，以及臉部表情。所以系統必須理解的是協同的人體動作，而不是孤立的靜態姿勢。

也因為這樣，我們的架構是分層的。

過去幾年，已經有許多團隊以及專業人士嘗試開發手語辨識工具。但受限於軟體與硬體條件，很多系統在實際使用上仍然有不少限制，或者部署起來不夠容易。

不過這幾年，AI 能力和硬體效能進步得非常快。這也是我們認為現在值得再試一次的重要原因。

第一層是相機擷取模組。我們使用即時 webcam pipeline，讓操作人員可以立即看到預覽畫面、追蹤品質，以及辨識結果。

第二層是 MediaPipe Holistic。這是我們的感知前端。它在同一條 pipeline 裡同時提供 pose、face、left hand 和 right hand landmarks。這是一個很重要的設計選擇，因為對 TSL 來說，手、上半身和臉之間的關係都很重要。

但 Holistic 只是前端。它提供的是 landmarks，不是語言理解。

所以第三層是 landmark 處理。原始 landmarks 會有雜訊，手有時會短暫消失，pose 的可見度也會受到光線和取景影響。在把資料送進辨識器之前，我們會做 smoothing、短暫 carry-forward、品質檢查、以 signer 為相對基準的 normalization，以及固定維度的 feature extraction。

目標很簡單：我們希望模型學到的是手語本身，而不是相機距離、人物在畫面中的位置，或 frame-to-frame 的抖動。

第四層是時間序列建模。

這很重要，因為手語是 sequence 問題。單一 frame 可能只能看到手型，但實際的意思往往取決於軌跡、節奏、雙手互動，以及姿勢轉換。

所以如果要用最簡單的方式說明 tech stack，大概就是：

- 相機擷取
- MediaPipe Holistic
- feature 處理
- sequence recognition
- text decoding

如果說得更精確一點，MediaPipe Holistic 是 feature extractor，而上層真正學習的辨識器，是一個 temporal sequence model。

第五層是活動偵測與切段。

在真實互動系統裡，使用者不會每一個 frame 都在做手語。我們需要一個方法去估計手語什麼時候開始、什麼時候結束。現在我們使用一個較輕量的 activity detector，把 idle frames 和 signing frames 區分開來，並且自動提出辨識 segment。

第六層是後端辨識與 decode 路徑。

用戶端的擷取堆疊負責感測與 feature extraction；後端負責 model loading、inference 和 decode。這種 hybrid 設計讓我們可以傳送 features，而不是原始影片。這對延遲、payload 大小和隱私都有幫助。

從工程角度來看，這仍然是一個早期原型。

它目前已經具備幾個主要 building blocks：

- 即時擷取應用程式
- landmarks overlay 與品質回饋
- 訓練資料匯出工具
- training pipeline
- evaluation 與 export tooling
- 後端 inference path
- decode layer

但有這些模組，並不代表問題已經解決。

它的意思是，我們現在已經有一個具體的系統，可以拿來測試、改進、以及持續學習。它仍然可能出錯，在被視為 production-ready 之前，還有很多重要挑戰需要處理。

同時我也想非常清楚地說：

這個專案目前還在早期階段，還沒有準備好進入 production。

我們今天並不宣稱已經具備 production-grade 的 TSL 辨識、production-grade 的 segmentation、production-grade 的 decoding，或 production-grade 的跨 signer 與跨環境泛化能力。

這點很重要，因為一個視覺上很吸引人的 demo，很容易讓人產生過高期待。在手語 AI 裡，困難的地方不是把 landmarks 畫出來，真正困難的是把整條 end-to-end pipeline 做成可信任的系統。

那麼主要挑戰是什麼？

第一個挑戰是資料。

這是最大的挑戰。

MediaPipe 可以提供 landmarks，但它不會直接提供 TSL dataset。要訓練出有用的辨識器，我們需要 signer-diverse 的資料，而且要在真實條件下收集：不同的人、不同的手語風格、不同的光線、不同的背景，以及不同的相機取景。

如果沒有這些資料，模型可能在受控 demo 中看起來很好，但一到真實使用環境就失效。

第二個挑戰是 feature consistency。

線上系統和離線訓練 pipeline 必須一致。如果 live system 的 normalization 做法和 training code 的預期不同，模型可能 offline 驗證看起來正常，但 online 就會失敗。這是很典型、但也很危險的失敗模式。

第三個挑戰是 segmentation。

判斷一個手語什麼時候開始、什麼時候結束，本來就很難。如果切得太早，會丟掉部分語意；如果切得太晚，又會把多個手語混在一起。目前的 activity detector 很有幫助，但 segmentation 仍然是影響準確率的關鍵瓶頸之一。

第四個挑戰是語言落差。

辨識動作，不等於產生可讀的中文文字。Gloss 的順序和書寫中文並不相同。所以即使辨識本身是對的，decode layer 仍然要處理改寫、歧義，以及語言呈現方式。

第五個挑戰是穩健性。

在真實世界裡，雙手會重疊、單手可能會消失、使用者可能離鏡頭太近或太遠、背景可能很雜亂，光線也會改變。一個可用的系統必須在這些條件下仍然維持穩定。

所以如果要總結這個專案帶給我們的工程教訓，我會這樣說：

MediaPipe Holistic 是感知基礎，但它不是完整解法。

真正的系統是整條 pipeline：

- 擷取
- Holistic landmark extraction
- landmark filtering 與 normalization
- temporal feature construction
- segmentation
- sequence recognition
- decoding
- confidence-aware output

接下來我想談，為什麼我們認為 edge AI 在這裡很重要。

雖然這個專案還很早期，但我們已經看到在 Intel 硬體上做 edge deployment 的潛力。

Intel OpenVINO 提供了一條實際可行的優化與部署路徑，讓訓練後的模型能在不同 Intel compute targets 上運行。

當我們看像 Panther Lake 這樣的新平台時，重要的不只是效能，還有 power efficiency。對一個可能需要持續在裝置端運行的手語系統來說，power efficiency 會直接影響散熱、電池續航、裝置尺寸，以及部署彈性。

我們也看到 heterogeneous compute 的價值：

- NPU 負責高效率 AI inference
- GPU 負責平行加速
- CPU 負責 orchestration 與系統控制

而在 workstation 等級的系統上，Arc Pro GPU computing 也提供了另一條路，適合做更重的實驗、模型開發，以及更強的本地 inference 配置。

為什麼這很重要？

因為這個機會不只是把 demo 跑得更快，而是有機會打造一個實際可部署的 edge AI stack，具備：

- 低延遲的本地 inference
- 更好的隱私，因為原始影片可以留在裝置端
- 更容易部署在 kiosk、輔助工具，以及 on-premise demo 系統上

所以我想留下的是一個平衡的訊息。

這不是一個完成品。它是一個早期、但認真在做工程驗證的原型。

令人鼓舞的地方在於，核心架構已經成形，而且結合 Intel edge AI 硬體後，我們看得到一條走向實際本地部署的可信路徑。

我們下一個里程碑其實很清楚：

- 蒐集更好的 signer-diverse 資料
- 訓練並驗證真正的 model artifact
- 讓後端完整跑在 model mode
- 持續改進 segmentation、decoding 和 robustness

如果我們能一步一步把這些缺口補起來，我們相信它有機會從原型成長為一個真正有用的 edge-deployed TSL system。

謝謝大家。

## 短版結語

如果你需要更短的結尾，可以用下面這段：

這個專案目前還很早期，還沒有準備好進入 production，但它的架構方向是清楚的：用 MediaPipe Holistic 做感知，用時間序列模型做辨識，再透過後端 decode 路徑輸出文字。現在最大的挑戰仍然是資料、segmentation、feature consistency 和 robustness。讓我們有信心的是 edge AI 方向：結合 Intel OpenVINO、Panther Lake 的 power efficiency、NPU 與 Arc Pro GPU computing，我們已經看見低延遲、重視隱私的本地 TSL 辨識潛力。

## 投影片摘要

### 第 1 張：問題定義

- TSL 辨識不只是手部追蹤
- 語意依賴雙手、身體、臉部與時間上的動作變化

### 第 2 張：目前技術堆疊

- 相機擷取模組
- MediaPipe Holistic
- feature 處理
- sequence recognition
- text decoding

### 第 3 張：目前已具備的內容

- 即時擷取原型
- 可匯出的訓練資料 artifacts
- training、evaluation 與 export pipeline
- 後端 inference path

### 第 4 張：誠實的現況

- 早期原型
- 尚未達到 production-ready
- 架構方向已經建立，但資料與驗證仍然有限

### 第 5 張：主要挑戰

- signer-diverse 資料
- segmentation
- feature consistency
- decoding 與語言落差
- 真實環境下的 robustness

### 第 6 張：為什麼是 Edge AI

- 低延遲本地 inference
- 更好的隱私
- 更實際的部署路徑
- Intel OpenVINO、Panther Lake、NPU、Arc Pro GPU

### 第 7 張：總結

- MediaPipe Holistic 是前端感知，不是完整解法
- 真正的價值在整條 end-to-end pipeline
- 原型還很早期，但技術方向有潛力
