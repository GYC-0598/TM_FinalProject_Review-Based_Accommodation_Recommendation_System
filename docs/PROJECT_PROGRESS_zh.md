# Airbnb 評論導向住宿推薦系統：成果與進度盤點

> 先前的進度盤點。人工評分 CSV 的最新驗證、檔案結構與重現方式請見[專案首頁](../README.md)。

盤點日期：2026-12-04。以本機資料夾的程式與實際輸出為主要依據，並查看 [GitHub 專案](https://github.com/GYC-0598/TM_FinalProject_Review-Based_Accommodation_Recommendation_System)。本機 HEAD 為 `8b4de36`；本次未拉取或變更遠端內容。

## 1. 先看這段：目前做到哪裡？

你記得的方向正確：利用 Airbnb 公開住宿評論，依照旅客重視的住宿面向推薦房源。現在已經有**資料整理、兩種文字分類模型的實驗輸出、房源特徵彙整，以及三種方法的離線推薦排名**。

最重要的未完成事項是**人工驗證與推薦成效評估**。目前不能宣稱「BERT 推薦比總評分推薦更好」：已有的分類指標支持 BERT 在 TRABL 測試集表現較好，但 Airbnb 跨領域分類測試及推薦 NDCG 尚未完成。

此外，本機沒有模型權重，也沒有完整 Airbnb 原始下載檔。這表示可以閱讀、分析現有成果，但不能直接重新推論全部評論或重建原始抽樣。

| 階段 | 實際狀態 | 證據 |
| --- | --- | --- |
| TRABL 訓練資料與前處理 | 已有資料及程式 | `data/*.jsonl`、`absa_common.py` |
| TF-IDF 與 BERT 訓練實驗 | 已保存指標與輸出；本次未重訓 | `output/metrics_*.json`、`train_history_bert.json` |
| Airbnb 推薦資料抽樣 | 已有整理後資料 | 100 間房源、1,200 則評論 |
| 房源面向分數 | 兩種模型皆已有輸出 | `profiles_tfidf.csv`、`profiles_bert.csv` |
| 三方法推薦排序 | 已有結果 | rating／tfidf／bert 均在排名檔中 |
| Airbnb 句子預標註 | 250 句皆有 LLM 回覆 | 17 批，ID 全數對上模板 |
| Airbnb 人工確認 Gold | 未見正式完成檔 | 模板與分工表狀態仍空白 |
| 推薦人工相關性評分 | 尚未填寫 | A/B 的 CSV 與 XLSX 相關性欄皆空白 |
| NDCG 與推薦比較圖 | 程式已有，結果未見 | 沒有正式 relevance_labels 與 ndcg 輸出 |
| 可操作網站／API | 尚未實作 | 有 JSON 介面範例，未見 Web/API 程式 |

## 2. 系統如何運作？

```text
TRABL Hotel 人工標註資料
  → 訓練 TF-IDF + Logistic Regression / BERT
  → 對 Airbnb 英文評論逐句分析七種面向
  → 按房源彙整正負情緒數量
  → 配合使用者偏好權重算分
  → 產生住宿排名
  → 用人工相關性評分計算 NDCG（尚待完成）
```

七個面向是清潔、地點、安靜程度、服務、設施、性價比、Wi-Fi。模型對每組「文字＋面向」輸出 Positive、Negative、Neutral 或 Not Mentioned。例如同一句「房間乾淨，但晚上很吵」可以同時是清潔正面、安靜負面。

實作屬於 ACSA（面向類別情緒分類），沒有抽取任意面向詞或文字範圍。評論彙總時可以產生 Mixed，但它不是模型的第五個訓練類別。

目前比較三種排序策略：

| 方法 | 使用資訊 | 是否反映偏好 |
| --- | --- | --- |
| Rating | Airbnb 整體評分除以 5 | 否 |
| TF-IDF ABSA | TF-IDF＋邏輯斯迴歸預測的面向分數 | 是 |
| BERT ABSA | BERT 預測的面向分數 | 是 |

這裡的 TF-IDF 是情緒分類模型，不是「使用者查詢和評論的 cosine similarity」。兩種 ABSA 使用同一個排序公式，主要比較文字模型帶來的差異。

推薦用面向分數為 `(正面句數+2)/(正面句數+負面句數+4)`；房源總分為各面向分數的偏好加權平均。沒有正負意見時得到 0.5，僅為平滑預設值，不表示住宿品質普通。Neutral 不計入正負意見分母。

20 組需求及權重由程式預先定義，尚未實作把使用者自由輸入轉換成權重，也沒有日期可訂性或價格上限的篩選流程。

## 3. 兩種資料各自扮演什麼角色？

### TRABL：用來訓練文字模型

原始 JSONL 筆數分別為 train 5,768、val 898、test 900；這些不是直接餵入模型的 pair 數。程式篩選 `hotels:`、預設採 annotator 1，將細類映射為七面向，再產生句段與面向配對。

以下數字來自 `output/dataset_summary.json`：

| 切分 | Hotel 評論 | 句段 | 訓練／評估配對 |
| --- | ---: | ---: | ---: |
| Train | 2,057 | 9,326 | 26,568 |
| Validation | 357 | 1,719 | 12,029 |
| Test | 382 | 1,724 | 12,064 |

訓練每句最多抽兩個未提及面向；驗證與測試使用全部候選面向。未提及是從缺少標註推導出的弱標籤，並非人工逐一確認。衝突配對會被排除，訓練程式也會檢查 Hotel 評論 ID 是否跨切分重複。

### Inside Airbnb：用來建立推薦與跨領域驗證

依 `output/recommendation/dataset_manifest.json` 記錄，來源是台北快照 `20260928021031`，原始規模為 6,367 間房源與 242,159 則評論；英文啟發式篩選後 114,596 則、符合房源條件 2,366 間。**原始規模來自既有 manifest，本次因原始檔缺失未重新計算。**

實際可讀到的推薦資料有：

- 100 間房源，每間 12 則評論，共 1,200 則。
- 抽樣評分帶分布為低 15、中 35、高 50；不代表台北全體房源分布。
- 評論日期涵蓋 2014-09-01 至 2026-09-27。
- 20 組偏好，各有固定 10 間評估候選，共 200 組需求×房源配對。
- 兩種 profile manifest 均記錄 35,609 組句子×面向推論，即 5,087 個句段乘以七面向。

原始 `data/listings.csv.gz`、`data/reviews.csv` 不在本機；目前 `data/` 只有 TRABL 三個切分檔。資料來源下載網址、取得日期與完整重現環境仍值得補到最終報告。

## 4. 已經得到的模型成果

以下為保存的 **TRABL Test** 指標，不是 Airbnb Gold 或推薦指標，本次沒有重新執行模型驗證。

| 指標 | TF-IDF | BERT |
| --- | ---: | ---: |
| Accuracy | 0.7919 | 0.9578 |
| 四分類 Macro-F1 | 0.4398 | 0.6556 |
| 三種情緒類別 Macro-F1 | 0.2947 | 0.5480 |
| 是否提及面向 F1 | 0.4599 | 0.8635 |

BERT 四分類 Macro-F1 比 TF-IDF 高約 0.2158。BERT 的三個 epoch 驗證 Macro-F1 為 0.6320、0.6443、0.6640，紀錄選擇第 3 個 epoch。

解讀時注意：Test 的 12,064 個配對中，有 10,573 個 Not Mentioned（約 87.64%）。因此不能只用 95.78% accuracy 展示模型效果。Neutral 在 Train 僅 115、Test 僅 24 個配對，也應呈現少數類別限制。程式中的「三情緒 Macro-F1」是在全體配對上限定三個計分標籤，並非先排除所有真值 Not Mentioned 的樣本。

各面向 Test 四分類 Macro-F1：

| 面向 | TF-IDF | BERT |
| --- | ---: | ---: |
| Cleanliness | 0.4013 | 0.6542 |
| Location | 0.2744 | 0.6209 |
| Quietness | 0.3383 | 0.6707 |
| Service | 0.3502 | 0.6841 |
| Facilities | 0.3507 | 0.6241 |
| Value | 0.2956 | 0.6436 |
| Wi-Fi | 0.2492 | 0.6771 |

### 推薦排名已經產生

| 檔案（位於 output/recommendation） | 筆數 | 內容 |
| --- | ---: | --- |
| recommendation_rankings.csv | 600 | 3 方法 × 20 需求 × 10 候選 |
| recommendation_top5.csv | 300 | 固定候選的 Top 5 |
| recommendation_rankings_all.csv | 6,000 | 3 方法 × 20 需求 × 100 房源 |
| recommendation_top5_all.csv | 300 | 全部房源的展示用 Top 5 |

這些證明已有排名輸出，但還不能證明排名符合人類偏好。NDCG 必須使用固定候選版，不能混用 `_all` 版。

## 5. 目前最關鍵的缺口：兩套人工評估

### A. Airbnb ABSA Gold：檢查「評論有沒有判對」

`samples/airbnb_annotation_template.csv` 有 250 句（150 random、100 challenge）。四份分工為 63、63、62、62 句。17 份 LLM 回覆共 250 個唯一 sentence_id，與模板 ID 完全一致，其中 27 句標記 `needs_review`。

但模板與分工表的 `review_status` 全空白，未見正式 `airbnb_gold.csv`、合併審查檔或 Airbnb 模型評估結果。`samples/example_gold_verified.csv` 只有兩筆示範，不能視為完成正式 Gold。

下一步先將預標註合併到審查檔：

```powershell
python -m annotation.merge_llm_labels --template ./samples/airbnb_annotation_template.csv --labels-dir ./output/annotation/llm_responses --out ./output/annotation/airbnb_for_review.csv
```

由人確認七面向標籤；完成者設為 `verified`，不適合者設為 `exclude`，形成正式 Gold。之後在模型權重恢復的環境執行：

```powershell
python -m evaluation.evaluate_airbnb_gold --backend tfidf --gold ./output/annotation/airbnb_gold.csv
python -m evaluation.evaluate_airbnb_gold --backend bert --gold ./output/annotation/airbnb_gold.csv
```

random 與 challenge 應分開報告。LLM 預標註不是人工正解，未解決的 Mixed 也不能直接標成 Neutral。

### B. 推薦相關性 Gold：檢查「推薦有沒有符合需求」

A/B 各 120 筆，重疊 40 筆，合計覆蓋 200 組唯一配對。已直接檢查 CSV 與 XLSX 的資料儲存格，兩人的 relevance 欄皆尚未填寫。

組員需依需求與提供的評論證據給 0–3 分，不參考模型結果或整體評分。Excel 的長 listing_id 必須保留文字格式。完成後匯出相應 CSV，執行：

```powershell
python -m evaluation.merge_human_evaluations
python -m evaluation.evaluate_ndcg --k 5 10
python -m evaluation.plot_ndcg --k 5
```

重疊配對差距達 2 分時，合併程式會要求先協調；其餘重疊評分取平均。預期產生 `relevance_labels.csv`、`ndcg_summary.csv`、逐案例結果、方法間差異及 Bootstrap 信賴區間。這些檔案目前未見。

## 6. 資料夾與程式導覽

| 檔案／目錄 | 負責內容 |
| --- | --- |
| absa_common.py | TRABL 解析、面向映射、弱負例、斷句、分類評估 |
| train_absa.py | 訓練 TF-IDF/BERT，選最佳驗證 checkpoint，輸出指標 |
| predict_absa.py | JSON 推論、句子／評論／房源彙整 |
| sample_airbnb.py | Airbnb 清理、英文句篩選、random/challenge 抽樣 |
| make_work_batches.py | 分工 CSV 與 LLM 請求批次 |
| llm_prompt_zh.md | 七面向預標註指令與疑難處理規則 |
| merge_llm_labels.py | 預標註合併，狀態設 pending_review |
| evaluate_airbnb_gold.py | 只評估人工 verified 的 Airbnb 句子 |
| prepare_recommendation_data.py | 房源／評論抽樣、需求權重、固定候選與盲評 CSV |
| recommendation_common.py | 推薦共用清理、分數與 NDCG 公式 |
| build_absa_profiles.py | 批次推論評論，建立房源七面向分數 |
| rank_recommendations.py | 三方法排序與 Top 5 匯出 |
| merge_human_evaluations.py | 驗證相關性標籤、處理重疊及重大分歧 |
| evaluate_ndcg.py | NDCG、Bootstrap 方法差異、探索性 Wilcoxon |
| plot_ndcg.py | NDCG 平均值與信賴區間圖 |
| data/ | TRABL 三個原始切分 |
| samples/ | Airbnb 句子模板、四人分工、17 個請求批次及格式範例 |
| output/annotation/llm_responses/ | 17 個 LLM 預標註回覆 |
| output/examples/ | JSON 輸入輸出範例與資料契約 |
| output/recommendation/ | 整理後 Airbnb 資料、人工工作表、profiles 與排名 |
| README*.md / NDCG_README*.md | 早期模型與後續推薦流程說明，部分進度已過時 |
| requirements*.txt | 模型與推薦流程依賴；重現時需合併考量版本約束 |

未見 Notebook、正式論文／簡報、Web 前端、FastAPI 服務或自動化測試套件。XLSX 已存在，但目前資料準備程式主要輸出 CSV，未見對應 XLSX 產生流程。

## 7. 需要避免的進度誤讀與重現問題

1. **README 已落後。** 舊文件說 BERT 尚未完成，但現在已有 BERT 訓練歷史、測試指標、100 間 profiles 和排名。應寫成「已保存 BERT 實驗成果，本機缺少權重」，不要再寫完全未訓練。
2. **權重缺失不等於沒有訓練成果。** `.gitignore` 排除 `output/models/`，而本機也確實沒有該目錄。需要從原訓練環境取回模型與 tokenizer，或重新訓練；舊分數不保證會由新環境精確重現。
3. **兩處彙整公式不同。** `predict_absa.py` 用 `(P+1)/(P+N+2)`、無意見回傳 null；推薦 pipeline 用 `(P+2)/(P+N+4)`、無意見回傳 0.5。報告應採實際推薦公式，未來接 API 要統一或清楚區別。
4. **現有模型不是以 Airbnb Gold 訓練。** 訓練來源是 TRABL Hotel；Airbnb 用於推論及另建人工測試。跨領域差距尚需量測。
5. **預設標註路徑與實際檔案不同。** 部分腳本預設找 `output/annotation/airbnb_annotation_template.csv`，現有模板在 `samples/`；應明確傳入路徑。
6. **目前有既有未提交修改。** 盤點開始時 `batch_001.json` 至 `batch_008.json` 已顯示修改；本次保留原樣，未覆寫、提交或推送。
7. **評估設計有範圍限制。** 20 組固定偏好、重複使用房源、英文規則篩選及歷史評論，都限制推論範圍。NDCG 代表離線人工偏好符合度，不等於實際訂房或住宿滿意度。

## 8. 建議的收尾順序

1. **先完成兩套人工標註。** 這是目前最直接阻礙研究結論的工作；已開始評分後不要重抽候選。
2. **找回模型權重與來源檔資訊。** 記錄實際訓練參數、套件版本、資料來源與快照，確保能重現。
3. **跑 Airbnb Gold F1。** 分開報 random/challenge 與各面向表現，說明跨領域效果。
4. **跑三方法 NDCG@5/@10。** 使用已保存的 profiles 與排名即可進入推薦評估，不必為此先重訓；呈現信賴區間與失敗案例。
5. **整理期末報告。** 依研究問題、資料來源、ABSA 方法、推薦公式、兩層評估、限制組織內容。
6. **視課程要求補 Demo。** 可先讓使用者調七個權重，從現有 profiles 排名並顯示支持句數；自由文字偏好解析與網站不是當前模型評估的必要前提。

可以向老師或組員如此描述目前成果：

> 我們已建立以住宿評論面向情緒為基礎的離線推薦流程，使用 TRABL Hotel 訓練 TF-IDF 與 BERT，並對 100 間台北 Airbnb、1,200 則評論建立房源特徵，產生三種方法的偏好排名。BERT 在保存的 TRABL 測試結果中優於 TF-IDF。目前正在完成 Airbnb 人工標註與推薦相關性評分，以驗證跨領域分類品質及推薦 NDCG。

## 9. 本次盤點範圍

已閱讀根目錄 Python 程式、中英文說明與介面契約，盤點子目錄檔案，解析 JSON/JSONL，統計 CSV 筆數與標註狀態，並直接檢查兩份 XLSX 的相關性儲存格。Python 原始碼語法解析及 JSON 解析通過。

這是程式、資料結構與既有產物的盤點，不是逐則評論的語意審查；未重新訓練模型、執行完整推論或聲稱重新驗證既有指標。未修改既有程式、資料、標註或排名。本文件中的現況以本機實際產物優先於舊 README；GitHub 頁面僅作專案結構與公開說明對照，未確認遠端與本機每個檔案逐位元相同。
