# 台北 Airbnb 住宿推薦：實驗資料與程式使用指南

> 歷史操作指南。請以[專案首頁](../../README.md)的結構、進度與入口為準。下方指令皆從 repo 根目錄執行。

本套工具建立三種**排名方法**：

- **Rating**：直接依 Airbnb `review_scores_rating` 排序，不考慮偏好。
- **TF-IDF ABSA**：用已訓練的 TF-IDF + Logistic Regression 分析評論七種特徵，再依使用者權重排序。
- **BERT ABSA**：將上述 ABSA 模型換成你訓練好的 BERT，其餘排序步驟相同。

**這次已用真實資料跑出 Rating 與 TF-IDF 的結果；BERT 需要你在本地 GPU 載入已訓練權重。人工 Ground Truth 尚未完成，因此正式 NDCG 尚無結果。**

## 已整理的資料

從你提供的台北 `listings.csv.gz` 與先前的 `reviews.csv` 整理：

| 檔名（均位於 `output/recommendation/`） | 用途 |
| --- | --- |
| `selected_listings.csv` | 100 間房源資訊（包含整體評分，**不能拿給盲評組員**） |
| `selected_reviews.csv` | 1,200 則經簡易英文篩選的評論，每間 12 則 |
| `model_input.jsonl` | 模型資料，每行一則評論，含 listing_id、review_id、text |
| `preference_cases.csv` | 20 組使用者需求＋七種特徵權重 |
| `evaluation_candidates.csv` | 每組需求固定 10 間房源，共 200 組需求×房源配對 |
| `human_evaluation_A.xlsx` | 給組員 A 的盲評工作表（120 筆） |
| `human_evaluation_B.xlsx` | 給組員 B 的盲評工作表（120 筆） |
| `profiles_tfidf.csv` | 已透過真實 TF-IDF 模型計算的 100 間房源特徵分數 |
| `recommendation_rankings.csv` | Rating 與 TF-IDF 各案例固定 10 間的排名，**供 NDCG** |
| `recommendation_top5.csv` | 對應 Top-5 |
| `recommendation_rankings_all.csv` | **Demo 用**，每組需求對全部 100 間排名 |
| `recommendation_top5_all.csv` | Demo 的 Top-5 |
| `dataset_manifest.json` | 抽樣統計、快照與限制 |

房源快照是 2026 年 9 月底的歷史資料，不代表目前可訂房；語言篩選採規則式啟發法，並非保證 100% 純英文。為了研究公平性，候選房源在模型預測前就已固定。

### 重要：不要搞混兩份 Gold Test Set

- `airbnb_gold.csv`：你們之前抽的 **250 句 ABSA 標註**，用來算 ABSA 的 F1。
- `relevance_labels.csv`：此次由組員針對「需求 × 住宿」給 **0–3 相關性分數**，用來算推薦系統的 NDCG。

前者**不能直接拿來算 NDCG**，後者也不能拿來測 ABSA F1。

## 1. 將程式與資料放入原 Repo

將 ZIP 中的 `.py` 與 `requirements_recommendation.txt` 放在 Repo 根目錄，保留 `output/recommendation/` 整個資料夾。你原本的 `train_absa.py`、`output/models/tfidf/`、`output/models/bert/` 不需要替換。

請把你下載的 `listings.csv.gz` 與 `reviews.csv` 放在 `./data/`；如果使用 ZIP 中已抽好的資料，則不一定要重跑抽樣腳本。

安裝套件：

```powershell
pip install -r requirements_recommendation.txt
```

本地 GPU 的 PyTorch CUDA 版本以 PyTorch 官方安裝頁為準。

## 2. （選用）重新整理原始資料

已完成的抽樣檔案隨 ZIP 提供，通常**不用重跑**。若要變更抽樣數量：

```powershell
python -m recommendation.prepare_recommendation_data --listings ./data/listings.csv.gz --reviews ./data/reviews.csv
```

**組員開始人工評分後，不要重新抽樣或改變 `evaluation_candidates.csv`，否則人工評分會對不上。**

## 3. 執行 ABSA 推論，建立房源特徵矩陣

```powershell
# 已在此環境使用先前的 TF-IDF 訓練模型實跑並附上輸出
python -m recommendation.build_absa_profiles --backend tfidf

# BERT 需先完成 train_absa.py 並在 output/models/bert/ 存好權重
python -m recommendation.build_absa_profiles --backend bert --batch-size 8 --pair-chunk 128
```

模型輸入是 `(句子, 特徵)`，輸出為 `Positive / Negative / Neutral / Not Mentioned`。每間房源的各特徵分數由 Positive/Negative 計數加上平滑得到：

\[
S=(Positive+2)/(Positive+Negative+4)
\]

沒有任何意見時分數暫設為 `0.5`，但**不代表真實住宿品質中等**，應一併檢查 `opinion_count`。目前是相同排名函式、不同 ABSA 模型的比較。

## 4. 產生推薦排名

```powershell
# 正式 NDCG：每個案例只排序固定的 10 間候選房源
python -m recommendation.rank_recommendations --methods rating tfidf bert

# 前端展示用：每組需求排序全部 100 間；另存為 *_all.csv
python -m recommendation.rank_recommendations --methods rating tfidf bert --scope all
```

如果尚未有 BERT 模型，將 `bert` 拿掉即可，ZIP 中的 TF-IDF 與 Rating 排名也已經產生。**`evaluate_ndcg.py` 永遠只讀沒有 `_all` 後綴的固定 10 間版本**。

## 5. 組員 A / B 如何進行人工盲評

分別交給組員 `human_evaluation_A.xlsx` 與 `human_evaluation_B.xlsx`。

1. 看 `preference_text`：這位使用者想找怎樣的住宿？
2. 看 `review_evidence`：同一間房源的 **12 則被選出來的評論全文**。
3. 在 `relevance` 填入 **0、1、2、3**：不符合、部分符合、大致符合、非常符合該需求。
4. `reviewer` 填評分人員，對模糊的評論可在 `notes` 備註。
5. **不要看 `selected_listings.csv` 裡的 overall rating，或任何模型結果。**
6. Excel 中 `listing_id` 必須保持**文字**型別；長達 19 位數的 ID 若被 Excel 轉數字會造成無法合併的錯誤。建議用提供的 `.xlsx` 原檔操作，完成後將 `Review Cases` 工作表匯出為 UTF-8 CSV，覆寫 `human_evaluation_A.csv`、`human_evaluation_B.csv`。

每人 120 筆，其中 40 筆重複評分，用來檢查一致性。若兩位對相同配對差 2 分以上，請討論修正。

## 6. 合併人工答案與 NDCG

```powershell
# 組員全部填好才執行
python -m evaluation.merge_human_evaluations

# 先有三種模型的排名，才能做三方比較
python -m evaluation.evaluate_ndcg --k 5 10
```

產生的主要結果：

- `relevance_labels.csv`：200 組完整人工相關性答案。
- `human_disagreements.csv`、`human_evaluation_stats.json`：人工評分一致性。
- `ndcg_by_case.csv`：每組需求與每種方法的 NDCG。
- `ndcg_summary.csv`：平均 NDCG@5 / @10。
- `ndcg_pairwise_comparison.csv`：配對差異、Bootstrap 95% 信賴區間與探索性 Wilcoxon 檢定。

另可繪製報告用圖表：

```powershell
python -m evaluation.plot_ndcg --k 5
```

產生 `ndcg_comparison_k5.png`（含 Bootstrap 信賴區間）。

這些是**固定候選集合的離線人工評估**，不等於真實旅客滿意度。相同房源會出現在不同情境，統計顯著性檢定也應以探索性結果解讀。

## 7. 注意事項

- 目前 TF-IDF / BERT 指的是**兩個 ABSA 模型**，不是純 TF-IDF Cosine Similarity 推薦；要新增後者可作為第四種 Baseline。
- 偏好權重目前已整理成 `preference_cases.csv`，**自然語言解析成權重的前端/NLU 不包含在本工具包**。
- 推薦目前沒有真實入住時間或房源可訂性過濾；價格的幣別也沒有獨立驗證。
- 不要將模型產生的分數當成 NDCG 的人工 Ground Truth。
- 若 GitHub repo 是公開的，建議先確認來源資料的再散布限制以及評論內容的隱私問題。

完整英文說明請參閱 [README.md](guide_en.md)。
