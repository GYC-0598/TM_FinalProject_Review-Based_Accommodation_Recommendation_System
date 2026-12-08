# 台北 Airbnb 評論分析與住宿推薦

專案用 TRABL 飯店評論訓練面向情緒分類（ACSA），再分析台北 Airbnb 的英文評論，將房源的七個面向分數用於住宿排序。

1. 從 TRABL 三個切分挑出 Hotel 評論，將細項映射到 Cleanliness、Location、Quietness、Service、Facilities、Value、Wi-Fi。模型輸入是「文字、面向」配對，輸出為 `Positive`、`Negative`、`Neutral`、`Not Mentioned`。最後一類主要由缺少面向標註的配對產生，屬於弱監督標籤。
2. 使用 TF-IDF + Logistic Regression 或微調後的 `bert-base-uncased` 推論 Airbnb 評論。推薦特徵以各房源各面向的正負句數計算 `(P+2)/(P+N+4)`，零正負證據時分數為 0.5。
3. 推薦程式依權重加總各面向分數並除以總權重，並以房源整體星等作為第三種排序基準。現有 20 個需求案例各有手工指定權重。固定候選排序供 NDCG 使用，`*_all.csv` 供展示。

## 檔案地圖

| 目錄 | 內容 |
| --- | --- |
| [absa/](absa/) | TRABL 前處理、兩種模型訓練、評論推論 |
| [annotation/](annotation/) | Airbnb 抽樣、分工、LLM 批次及預標註合併 |
| [recommendation/](recommendation/) | 台北房源取樣、房源特徵彙整、離線排序 |
| [evaluation/](evaluation/) | Airbnb 人工 Gold 分類評估、推薦盲評合併、NDCG、統計比較與繪圖 |
| [data/](data/) | TRABL 的 train、val、test；重抽 Airbnb 時另需原始 `listings.csv.gz` 和 `reviews.csv` |
| [samples/](samples/) | Airbnb 250 句標註模板、分工及 LLM 請求範例與批次 |
| [output/](output/) | 根目錄保存 TRABL 指標、混淆矩陣、訓練歷史與推論產物；`annotation/` 保存 LLM 回覆；`examples/` 保存 JSON 範例；`recommendation/` 保存已整理的資料、人工評分表、房源特徵和排名 |
| [docs/](docs/) | 歷史操作指南、統計設計、進度、標註指令與介面檢查 |

## 目前成果與重現條件

- 保存的 TRABL Test 四分類 Macro-F1 為 TF-IDF **0.4398**、微調 BERT **0.6556**。這組數字衡量 TRABL 分類。
- 保存的 Airbnb 產物涵蓋 **100 間房源、1,200 則評論、20 個偏好案例**。固定候選有 200 組需求／房源配對，兩份人工評分 CSV 各有 120 筆，包含重疊評分。正式 Airbnb 句子級 `airbnb_gold.csv` 仍未出現在工作區。
- 由專案的 [Google Drive 權重資料夾](https://drive.google.com/drive/folders/1Aoicd_9P-HV_cYf9FRpjK9K3yp9PZl8X) 還原 TF-IDF 至 `output/models/tfidf/`，並還原 BERT 權重及 tokenizer 至 `output/models/bert/`。權重由 Git 忽略。這份 TF-IDF 權重使用 scikit-learn 1.9.1，請從專案的 `.venv` 執行。離線排序也可直接用已保存的 profiles。

用 Drive 權重重跑兩套模型，針對 1,200 則評論各推論 35,609 組文字／面向配對。100 間房源的兩份特徵表與 600 筆固定候選排名都與原檔一致。重新合併人工評分後，200 組配對全數通過檢查。推論範例、房源特徵、排名及 NDCG 結果見 [重跑輸出](output/reproduction/drive_models/)。

| 方法 | NDCG@5 | NDCG@10 |
| --- | ---: | ---: |
| 整體星等 | 0.8841 | 0.9455 |
| TF-IDF | 0.8894 | 0.9400 |
| 微調 BERT | 0.9033 | 0.9515 |

三組方法在兩個 K 的成對差值，其 95% Bootstrap 信賴區間皆包含 0。兩位評分者合計 240 筆判斷中，有 214 筆落在 2 或 3 分。較細尺度能否提高辨識力，仍需以重新盲評驗證。

## 常用指令

### 啟動七滑桿 Demo

從 repo 根目錄執行。若環境尚未安裝 Web 依賴，先執行第一行。

```powershell
& .venv/Scripts/python.exe -m pip install -r requirements_web.txt
& .venv/Scripts/python.exe -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000
```

開啟 [本機 Demo](http://127.0.0.1:8000) 或 [API 文件](http://127.0.0.1:8000/docs)。Demo 提供七面向權重的 Top 5、三套模型的英文評論情緒推論，以及分類與 NDCG 結果。第一次分析評論時，服務會從本機載入所選模型；已算好的房源排行可直接查詢。詳見 [前後端介面](docs/api-readiness.md)。

### 離線模型與評估

從 repo 根目錄執行。依工作安裝 `requirements.txt`（訓練與推論）或 `requirements_recommendation.txt`（推薦與評估）；BERT 使用符合環境的 PyTorch。輸出預設指向 `output/`，重跑前可用 `--output-dir` 或 `--output` 指定實驗輸出。

本機還原 Drive 模型時使用的環境為 Python 3.13、scikit-learn 1.9.1、PyTorch 2.15.0 CPU 與 Transformers 4.57.6。在 PowerShell 中可先執行 `& .venv/Scripts/Activate.ps1`，或將以下指令中的 `python` 換為 `& .venv/Scripts/python.exe`。

```powershell
python -m absa.train_absa --backend tfidf
python -m absa.train_absa --backend bert
python -m absa.predict_absa --backend tfidf --input output/examples/demo_input.json --output output/demo_predictions.json
python -m annotation.merge_llm_labels --template samples/airbnb_annotation_template.csv --labels-dir output/annotation/llm_responses
python -m evaluation.evaluate_airbnb_gold --backend tfidf
python -m recommendation.build_absa_profiles --backend bert
python -m recommendation.rank_recommendations --methods rating tfidf bert
python -m evaluation.merge_human_evaluations
python -m evaluation.evaluate_ndcg --k 5 10
python -m evaluation.plot_ndcg --k 5
```

## 專案文件

- [前後端介面檢查](docs/api-readiness.md)
- [原始 BERT 凍結對照與重跑方式](docs/absa/frozen-bert-experiment.md)
- [NDCG 與人工評分分析](docs/ndcg-labeling-zh.md)
- [後續待辦](TODO.md)與[協作規則](AGENTS.md)
- [統計分析規格](docs/statistics_plan_zh.md)與[先前進度盤點](docs/PROJECT_PROGRESS_zh.md)
- ABSA 操作指南 [中文](docs/absa/guide_zh.md)／[英文](docs/absa/guide_en.md)
- 推薦操作指南 [中文](docs/recommendation/guide_zh.md)／[英文](docs/recommendation/guide_en.md)
- [Airbnb 預標註指令](docs/annotation/llm_prompt_zh.md)
