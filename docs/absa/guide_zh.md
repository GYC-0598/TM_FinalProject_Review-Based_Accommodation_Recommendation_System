# TRABL Hotel ABSA：BERT 訓練 + TF-IDF Baseline + Demo JSON 介面

> 歷史操作指南。請以[專案首頁](../../README.md)的結構、進度與入口為準。下方指令皆從 repo 根目錄執行。

這個專案做的是 **Aspect Category Sentiment Analysis (ACSA)**：輸入英文評論文字與特徵，輸出 `Positive` / `Negative` / `Neutral` / `Not Mentioned`。**它不是直接訓練一個推薦排名模型。** 若要推薦房源，使用 `predict_absa.py` 的 `listing_profiles`，搭配使用者偏好、價格篩選與獨立的排序演算法。

## 1. 檔案位置

```text
project/
├── train_absa.py
├── predict_absa.py
├── absa_common.py
├── requirements.txt
├── data/
│   ├── train.jsonl   # 亦接受 train.json
│   ├── val.jsonl
│   └── test.jsonl
└── output/
    ├── examples/
    │   ├── demo_input.json
    │   └── demo_output_tfidf.json  # 在本次提供的套件中是實際推論結果
    ├── dataset_summary.json        # 訓練後產生
    ├── models/
    │   ├── tfidf/model.joblib
    │   └── bert/{config.json, model.safetensors, tokenizer...}
    ├── metrics_tfidf.json
    ├── metrics_bert.json
    ├── confusion_matrix_tfidf.csv
    ├── confusion_matrix_bert.csv
    └── predictions.json
```

**所有模型、指標與推論輸出放在 `./output/`；只從 `./data/` 讀取訓練資料。** 你的附件其實是 JSONL（一行一筆），程式支援 `.jsonl` 或 `.json`（逐行 JSON 或 JSON 陣列）。

## 2. 環境安裝

Python 3.10+。可先建立虛擬環境。BERT 建議用 GPU，先依 PyTorch 官方網站安裝與 CUDA 相符的版本（CPU 版也可，但很慢）：

```bash
pip install -r requirements.txt
```

使用到的模型 `bert-base-uncased` 初次訓練需要連線下載，也可以透過 `--model-name` 指定本地已下載的 checkpoint。

## 3. 訓練

```bash
# CPU 也能跑的對照組
python -m absa.train_absa --backend tfidf

# 主要 ABSA 模型：BERT Fine-tuning
python -m absa.train_absa --backend bert --model-name bert-base-uncased --epochs 3 --batch-size 16

# VRAM 不足可調低 batch size，或者使用 gradient accumulation
python -m absa.train_absa --backend bert --batch-size 8 --grad-accum 2
```

可調整 `--data-dir`, `--output-dir`, `--train-neg-per-snippet`, `--max-length` 等參數（執行 `--help`）。

### 真正的 TRABL 資料處理

- 以 `id_source` 前綴 `hotels:` 篩選 Hotels，排除 Destinations / Attractions。
- 同一評論兩位標註者分開記錄，**預設只用 annotator=1**；不把標註紀錄當作兩篇獨立評論。
- `label` 為字串化 Python 列表，使用 `ast.literal_eval` 安全解析，不使用 `eval`。
- 從每一筆標註的 `snippet` 取出短文字，不拿整篇長評論硬套某一段的情緒。
- 把 TRABL 原始 `aspect category` 映射為七種高階類別：`Cleanliness`, `Location`, `Quietness`, `Service`, `Facilities`, `Value`, `Wi-Fi`。映射表位於 `absa_common.py`，未映射的原始特徵不建立正向標籤。
- 同一片段同一高階類別若同時有正負面標註，因為四分類無法表示 Mixed，**丟棄有衝突的 pair**，避免任意貼標。
- 其他未被標註的七種特徵視作 **合成弱負例 (Not Mentioned)**。這依賴原始標註完整性的假設，可能有錯；請把它當作模型 Baseline 的限制。
- 訓練集預設每段最多抽兩個合成負例，以避免 `Not Mentioned` 類別極度不平衡；Validation/Test 使用全部候選特徵，以符合真實輸入。資料切分沿用 TRABL 官方切分，檢查同一 Hotel `id_source` 不跨 Train/Val/Test。
- `Wi-Fi` 在 TRABL Hotel 子集原始標註較少，結果可能不穩定。每種特徵需另外檢查 Recall/F1。
- `metrics_*.json` 包含四分類 Macro-F1、情緒三分類 Macro-F1、是否提及二分類 F1、Confusion Matrix、每個 Aspect 的 Macro-F1。後兩者可以幫助發現即使總體分數高，特定情緒或少數 Aspect 仍判不準。

**提醒：這是 category-conditioned sentiment classification，不是完整的 ABSA term/span extraction；且自動合成的 Not Mentioned 不等於人工標註 Gold Negative。** 為了確認跨 Hotel→Airbnb 領域的真實品質，需另外建立人工驗證的 Airbnb Gold Test Set。

## 4. 推論介面：給後續 FastAPI / Demo 用

JSON 輸入範例：`./output/examples/demo_input.json`

```json
{
  "reviews": [
    {"review_id":"r001", "listing_id":"A101", "text":"The room was clean but noisy."},
    {"review_id":"r002", "listing_id":"B202", "text":"The host was friendly."}
  ],
  "aspects": ["Cleanliness", "Quietness", "Service"]
}
```

在專案根目錄執行：

```bash
python -m absa.predict_absa --backend tfidf --input ./output/examples/demo_input.json --output ./output/predictions_tfidf.json
python -m absa.predict_absa --backend bert --input ./output/examples/demo_input.json --output ./output/predictions_bert.json
```

不提供 `aspects` 時預設分析所有七種特徵。輸入 `listing_id` 可為字串或整數；不提供時只產出評論層級預測、不彙整房源。

JSON 輸出主要有：

- `reviews[].sentences[].aspects[aspect].label`、`confidence`、`probabilities`：逐句、逐特徵模型預測，四分類。
- `reviews[].aspects[aspect].label`：評論層級彙總；若不同句對同一特徵一正一負，額外用 `Mixed` 表示（不是模型第五個訓練標籤）。
- `listing_profiles[].aspects[aspect].positive/negative/neutral/not_mentioned`：逐句計數。
- `listing_profiles[].aspects[aspect].smoothed_positive_rate`：有情緒意見時 `(pos+1)/(pos+neg+2)`；若沒有人提及 / 只有 Neutral 為 `null`，**不能當負面**。這個比率不是已校準的房源品質評分。

預設用英文標點簡易斷句，長句會以 `--max-length` 截斷；完整多語言或長篇評論可換更強的 segmentation。各類別機率不是保證校準的真實機率，正式 Demo 應展示模型的不確定性。

前端可以呼叫 Python 服務載入模型一次，然後重複使用相同 Predictor；不需要每次請求重新 Fine-tune。推薦排序實作可讀 `listing_profiles`，再做權重計算與 NDCG 評估。

## 5. 評估與研究限制

- 這裡的 Test 指標評估 **ABSA 模型**，並非推薦品質；推薦系統需另與 Rating-Based / TF-IDF-Based 用人工相關性標籤比較 NDCG@5。
- 七個面向不是 TRABL 的完整原始標註種類；原始 `wifi connection` 等稀有特徵樣本不多。
- `Not Mentioned` 是從未標註面向推導的弱標籤，會導致評估偏差；若希望做嚴格研究，需在人工標註測試集上再次評估。
- 某些面向例如 *Facilities* 很廣，若日後要回答「樓層高」「有洗衣機」之類需求，須擴充類別及資料；不能把高樓層與安靜畫上等號。
- 在本專案提供的 `demo_output_tfidf.json` 是用 CPU TF-IDF baseline 真實推論的結果（不是 BERT），**BERT 權重需要在可下載 pretrained checkpoint 的環境實際訓練後才會生成。本環境無法下載 Transformers 套件與 pretrained checkpoint，因此這裡未執行 BERT Fine-tuning；程式是供你的 Colab／GPU 環境運行**。
