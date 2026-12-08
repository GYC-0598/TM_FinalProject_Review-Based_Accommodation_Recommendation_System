# 統計分析專案 Spec：住宿推薦效果與評論面向分析

## 1. 專案目標與背景

我們沿用 Text Mining 專案的成果，完成兩個統計實驗：

| 實驗 | 研究問題 | 分析單位 |
| --- | --- | --- |
| 實驗一：推薦效果 | TF-IDF 與 BERT 推薦，相較於依整體星等排序，是否提高 NDCG？ | 20 組住宿需求 |
| 實驗二：面向與星等 | 哪些評論面向分數與整體星等有關？考慮其他面向後，關係是否仍存在？ | 100 間房源，依證據完整度篩選 |

### Text Mining 已完成的工作

我們已訓練 TF-IDF + Logistic Regression 與 BERT，將 Airbnb 評論轉成清潔、地點、安靜、服務、設施、性價比、Wi-Fi 七個面向的情緒分數。

可以把模型想成閱讀評論的助理：TF-IDF 主要利用詞彙線索，BERT 結合上下文，判斷每個面向是正面、負面、中立或未提及。例如「房間乾淨，但晚上很吵」，會得到清潔正面、安靜負面。

```text
TRABL 標註資料 → 訓練 TF-IDF／BERT
                           ↓
Airbnb 評論 → 面向情緒分類 → 每間房源的七面向分數
                                      ↓
                         依需求權重加權 → 推薦排名
```

面向分數的公式為：

`score = (positive + 2) / (positive + negative + 4)`

`positive`、`negative` 是模型判定的正負面句數。加上固定數字是平滑處理，避免少量評論就產生極端分數。推薦分數則是七面向分數的偏好加權平均；TF-IDF 與 BERT 使用相同的排序公式。

目前已有兩模型的房源分數、三方法推薦排名，以及 A／B 各 120 筆人工推薦評分。接下來要合併人工答案、計算 NDCG，並完成兩個實驗的統計分析；可直接使用現有成果，不需重訓模型。

## 2. Dataset 與主要檔案

| Dataset | 資料來源 | 用途 |
| --- | --- | --- |
| TRABL Hotel 子集 | 外部研究資料集，附原作者的面向情緒標註 | 訓練與測試文字模型 |
| Inside Airbnb 台北資料 | 公開房源資訊、整體星等與評論 | 兩個統計實驗的主要資料來源 |

本專案使用 Inside Airbnb 的台北快照 `20260928021031`，整理後包含：

- **100 間房源、每間 12 則評論，共 1,200 則**，經規則式英文篩選。
- 評論日期為 2014-09-01 至 2026-09-27。
- 按整體評分帶抽樣：低 15 間、中 35 間、高 50 間。
- 團隊設計 **20 組住宿需求**，各有七面向權重及固定 10 間候選，共 **200 組需求 × 房源配對**；不同需求可重複使用房源。

下列檔案均位於 `output/recommendation/`：

| 檔案 | 內容與來源 |
| --- | --- |
| `selected_listings.csv` | 公開資料整理後的房源資訊，包含 `listing_id`、`rating` |
| `selected_reviews.csv` | 抽樣的 1,200 則公開評論 |
| `preference_cases.csv` | 團隊設計的需求文字與七面向權重 |
| `evaluation_candidates.csv` | 每組需求預先固定的 10 間候選 |
| `profiles_tfidf.csv`、`profiles_bert.csv` | 模型預測後彙整的面向分數與正負意見數 |
| `human_evaluation_A.csv`、`human_evaluation_B.csv` | 組員標註的 0–3 需求相關性分數 |
| `recommendation_rankings.csv` | 三方法在固定候選上的排名，共 600 列 |

## 3. 實驗一：推薦方法是否提高 NDCG？

### 3.1 研究問題與資料來源

**同一組需求下，TF-IDF／BERT 是否比 Rating baseline 更能把符合需求的住宿排在前面？**

| 資料類型 | 內容 | 實驗用途 |
| --- | --- | --- |
| Public dataset | 房源、評論、整體星等 | 提供候選與人工閱讀證據；星等用於 Rating 排序 |
| 團隊設計 | 20 組需求、權重及候選 | 定義評估情境 |
| 我們 labeled | 需求 × 房源的 `relevance` | 作為推薦評估的人工答案 |
| Model calculate | TF-IDF／BERT 面向分數 | 計算兩種方法的加權推薦排名 |
| 程式計算 | NDCG 與方法間差值 | 作為統計分析資料 |

比較三種排序：Rating 依整體星等；TF-IDF 與 BERT 依各自面向分數的偏好加權平均。三方法使用相同候選與人工答案。

### 3.2 人工評分與 NDCG

組員閱讀需求與每間房源的 12 則評論，盲評其相關性：**0 不符合、1 部分符合、2 大致符合、3 非常符合**。每組需求的全部 10 間候選都有評分，評分者不參考模型結果或整體星等。

A／B 各 120 筆，其中 40 筆重疊，合計涵蓋 200 組配對。單人評分採原值，雙人評分取平均；相差至少 2 分時先協調再合併。目前 CSV 已填完，40 筆重疊中有 27 筆相同，沒有相差至少 2 分的配對。

**NDCG 可以理解為「把符合需求的住宿放到前面的成績」**，越接近 1 越好。主要指標為 NDCG@5，NDCG@10 作為補充。

計算方式：

1. 依某方法的排名，取前五名的人工 relevance。
2. 計算 DCG：第 r 名的貢獻為 `(2^relevance − 1) / log2(r + 1)`。
3. 將同組 10 間依人工分數排序，算出理想前五名的 IDCG。
4. `NDCG@5 = DCG@5 / IDCG@5`。

評估使用 `recommendation_rankings.csv`；`*_all.csv` 是全 100 間的展示排名。若一組人工分數全為 0，現有程式回傳 NDCG=0，分析時另標記並補做排除此類案例的比較。

### 3.3 分析表與假設

一列代表一組需求：

| case_id | Rating NDCG@5 | TF-IDF NDCG@5 | BERT NDCG@5 | TF-IDF − Rating | BERT − Rating |
| --- | --- | --- | --- | --- | --- |
| case_01 | … | … | … | … | … |
| … | … | … | … | … | … |
| case_20 | … | … | … | … | … |

每個比較有 **20 個配對差值**，正值代表模型方法較好。以平均改善量 μ 設定單尾假設：

| 比較 | H0 | H1 |
| --- | --- | --- |
| TF-IDF − Rating | μ ≤ 0 | μ > 0 |
| BERT − Rating | μ ≤ 0 | μ > 0 |

### 3.4 統計分析步驟

| 步驟 | 方法 | 要回答的問題 |
| --- | --- | --- |
| 描述結果 | 平均 NDCG、標準差、平均差、勝／平／負次數 | 各方法表現如何，改善多少？ |
| 主要檢定 | 單尾配對 t 檢定，兩個主要 p 值做 Holm 校正，α=0.05 | 是否有證據支持平均改善？ |
| 不確定性 | 配對 Bootstrap 5,000 次，seed=20261201，平均差的雙尾 95% CI | 改善量估計有多精確？ |
| 補充分析 | 雙尾 Wilcoxon signed-rank | 差值的位置是否偏離 0？ |
| 次要比較 | BERT vs. TF-IDF、NDCG@10 | 模型間差異及不同 K 的結果是否一致？ |

檢定前查看配對差值分布與極端值；Wilcoxon 在差值對稱假設下檢驗位置差。Bootstrap 以需求為單位重抽，同組三方法一起保留。由於需求是團隊設計且重複使用房源，統計推論定位為探索性。

### 3.5 執行與交付

在專案根目錄執行：

```powershell
python -m evaluation.merge_human_evaluations
python -m evaluation.evaluate_ndcg --k 5 10 --bootstrap 5000 --seed 20261201
python -m evaluation.plot_ndcg --k 5
```

程式會產生 `relevance_labels.csv`、`ndcg_by_case.csv`、`ndcg_summary.csv`、`ndcg_pairwise_comparison.csv` 與圖表。既有工具已有 Bootstrap 與雙尾 Wilcoxon；**配對 t 檢定與 Holm 校正需另行實作**。整理 pairwise 結果時，統一差值方向為「模型 − Rating」。

交付內容：逐案例分析表、三方法比較圖、逐案例差值圖，以及包含平均差、95% CI、原始／校正 p 值的結果表。

## 4. 實驗二：哪些面向與整體星等有關？

### 4.1 研究問題與資料來源

**哪些面向情緒分數與整體星等關聯較強？考慮其他面向後，各面向還提供多少額外解釋資訊？**

| 資料類型 | 來源 | 分析角色 |
| --- | --- | --- |
| Public dataset | `selected_listings.csv` 的 `rating` | 應變數 Y：整體星等 |
| Public dataset | 抽樣的 Airbnb 評論 | 面向分數的原始文字來源 |
| Model calculate | `profiles_bert.csv` 的 `*_score` | 解釋變數 X：面向情緒分數 |
| Model calculate | `*_opinion_count` | 篩選具有情緒證據的房源 |
| 我們 labeled | 本實驗不使用人工推薦 relevance | 可獨立於實驗一進行 |
| 延伸資料 | `profiles_tfidf.csv` | 比較更換模型後的分析結果 |

以字串 `listing_id` 一對一合併星等與 profiles，**一列是一間房源**。

### 4.2 分析樣本與變數

主要採用 BERT 的**清潔、地點、服務、設施**四面向，因為這四項證據最完整。

| 面向 | 欄位前綴 | 沒有正負意見的房源數／100 |
| --- | --- | ---: |
| 清潔 | `cleanliness` | 2 |
| 地點 | `location` | 0 |
| 服務 | `service` | 0 |
| 設施 | `facilities` | 0 |
| 安靜 | `quietness` | 20 |
| 性價比 | `value` | 11 |
| Wi-Fi | `wi_fi` | 72 |

`opinion_count=0` 時，原公式的 0.5 是預設值；在分析表中將其標為缺少證據。主要樣本保留四面向皆有正負意見、rating 與 score 完整的房源，預期 **98 間**。

安靜與性價比可作延伸分析，Wi-Fi 先呈現描述統計。記錄各階段樣本數及排除原因。

### 4.3 分析流程

**步驟一：描述資料**

統計星等、四面向分數與意見數的平均、標準差、範圍；畫出星等分布、面向對星等的散點圖，以及面向間相關矩陣。

**步驟二：Spearman 相關分析**

分別回答「某面向分數較高，星等是否也傾向較高？」

- 對四面向各計算 Spearman rho。
- 雙尾假設：`H0: rho=0`；`H1: rho≠0`。
- 四個 p 值做 Holm 校正，α=0.05。
- 報告 rho、95% CI、樣本數與校正後 p 值；CI 使用房源配對 Bootstrap 5,000 次，seed=20261201。

**步驟三：多元線性迴歸**

將四面向一起放入模型，回答「考慮其他面向後，某面向是否仍與星等有關？」

`rating = beta0 + betaC × Z_cleanliness + betaL × Z_location + betaS × Z_service + betaF × Z_facilities + error`

X 先標準化：`Z = (score − mean) / sd`，Y 維持原始星等。如此各係數都表示「面向分數高一個標準差，對應多少星等差異」。

例如，假設清潔係數為 0.08，表示其他面向相同時，清潔分數高一個標準差，與平均高 0.08 星相關。

- 使用 OLS 估計，搭配 HC3 穩健標準誤。
- 個別檢定：`H0: beta=0`；`H1: beta≠0`。四面向 p 值另成一組做 Holm 校正。
- 整體檢定：四個係數是否全部為 0，採與 HC3 一致的聯合 Wald／F 檢定。
- 報告係數、95% CI、p 值、R² 與調整後 R²。

**步驟四：比較相對解釋力**

| 指標 | 意義 |
| --- | --- |
| 標準化 X 的迴歸係數 | 各面向增加一個標準差所對應的星等差異 |
| Partial R² | 其他面向已納入後，某面向額外解釋的剩餘變異比例 |

Partial R² 透過完整模型與移除該面向的模型計算，兩者使用相同房源：

`partial R² = (SSE_reduced − SSE_full) / SSE_reduced`

SSE 是殘差平方和。將係數、區間與 partial R² 放在同一張表，呈現各面向的關聯方向及額外解釋力。

### 4.4 模型檢查與延伸分析

主要模型檢查殘差圖、面向相關矩陣、VIF 與 Cook's distance，了解非線性、共線性及影響較大的房源。

可選的延伸分析：

- 用 TF-IDF 面向分數重做相同分析，比較模型來源的差異。
- 將證據門檻從至少 1 個正負意見提高至至少 3 個，觀察結果是否穩定。
- 加入安靜與性價比，比較四面向與六面向模型。

比較模型時使用共同的可用房源。分析結果的範圍是這批依星等分層抽樣的房源；面向分數由每間 12 則評論估計，整體星等涵蓋的評論範圍可能不同。

### 4.5 交付內容

- 房源分析表：ID、rating、面向 score／opinion_count／Z、納入狀態。
- 描述統計、分布圖、散點圖與相關矩陣。
- Spearman 結果表、迴歸係數表與模型摘要。
- Partial R² 比較表與模型診斷圖。

## 5. 分工與執行順序

| 工作 | 要完成的內容 |
| --- | --- |
| 資料整理 | 確認輸入版本、ID、筆數，建立兩個實驗的分析表 |
| 實驗一 | 合併人工評分 → NDCG → 配對檢定與 CI → 圖表 |
| 實驗二 | 合併房源與 profiles → 篩選樣本 → 相關與迴歸 → 診斷與圖表 |
| 報告整合 | 背景與 Dataset → 實驗一 → 實驗二 → 研究結果 |

兩個實驗可分工同時進行。建議使用 Python 的 pandas、NumPy、SciPy、statsmodels 與繪圖套件，記錄套件版本與隨機種子。

新增程式放在 `analysis/`，結果分別存於 `output/statistics/experiment_1/` 與 `output/statistics/experiment_2/`，保留原始輸入檔。

## 6. 實跑結果與取捨

從根目錄執行 `python -m evaluation.statistics_experiments`。實作放在既有的 `evaluation/`，輸出另存於 `output/statistics/`。版本、輸入檔 SHA-256、Bootstrap 次數 5,000 與 seed 20261201 記在 [執行紀錄](../output/statistics/run_metadata.json)。沿用原人工評分和既存模型輸出。

### 6.1 推薦模型的統計比較

原規格的主要分析是 TF-IDF、微調 BERT 各自與整體星等基準比較，以 NDCG@5 做單尾配對 t 檢定並校正兩個主要比較。增加的分析用同一批 20 案比較三個分類模型，整體用 Friedman 檢定，三組成對比較以雙尾配對 t 檢定，各 K 分開做 Holm 校正。平均差的 Bootstrap 以案例為抽樣單位，區間未做多重比較校正。 [詳細配對檢定](../output/statistics/experiment_1/paired_tests.csv) · [逐案差值圖](../output/statistics/experiment_1/paired_differences.png)

| 方法 | NDCG@5 | NDCG@10 |
| --- | ---: | ---: |
| 星等基準 | 0.8841 | 0.9455 |
| TF-IDF | 0.8894 | 0.9400 |
| 凍結 BERT | 0.8723 | 0.9419 |
| 微調 BERT | 0.9033 | 0.9515 |

主要比較的 Holm p 值為 TF-IDF 對星等 0.4341、微調 BERT 對星等 0.3916。三模型整體比較 Friedman p 值為 @5 的 0.6119、@10 的 0.5111。三模型的雙尾成對 Holm 校正後最小 p 值為 0.4635。微調 BERT 對凍結 BERT 的 @5 平均差為 +0.0310，95% Bootstrap CI 為 −0.0064 至 +0.0727。以目前 20 個案例，尚無足夠證據確認模型間或相對星等基準的穩定差異。

配對保留了各案例的候選難度。部分房源跨案例重複，案例也由團隊設計，因此區間和 p 值是探索性結果。@5 有較多同分，也存在個別大差值，例如微調 BERT 對 TF-IDF 的最低差為 −0.2947。成對 Wilcoxon 提供另一項檢查。這些結果仍容許實務上有意義的差異。 [方法分布圖](../output/statistics/experiment_1/ndcg_by_method.png)

### 6.2 哪些面向與星等關聯較強

主分析共 98 間房源，四個面向都至少有 1 則正負證據。四個面向與星等的 Spearman 相關均為正，且 Holm 校正後皆低於 0.05，設施最高（ρ = 0.717）。同時納入四個面向後，只有**設施**通過個別 Holm 校正。設施分數高一個標準差與 **+0.0985 星**相關（HC3 95% CI +0.0476 至 +0.1493，Holm p = 0.000875，partial R² = 0.230）。整體 R² 為 0.483，調整後 R² 為 0.460，HC3 聯合檢定 p < 0.001。 [Spearman](../output/statistics/experiment_2/spearman.csv) · [迴歸係數](../output/statistics/experiment_2/ols_hc3.csv) · [診斷圖](../output/statistics/experiment_2/ols_diagnostics.png)

設施方向在提高證據門檻、加入安靜及性價比、移除 Cook 距離最大的觀察值時維持為正。以同一批房源換用 TF-IDF 特徵後，設施仍為正（+0.0655 星），Holm p = 0.0556，顯示推論會隨特徵模型改變。主要模型的 VIF 約為 1.14–1.77，最大 Cook 距離為 0.219。四面向的完整樣本及 HC3 可降低缺失預設分與異方差對分析的影響。相對地，加入證據較少的安靜和性價比會將樣本縮至 68 間，Wi-Fi 只有 28 間有正負證據。本批房源按星等分層抽樣，評論面向同樣來自過往入住體驗，因此係數是樣本內關聯。 [敏感度分析](../output/statistics/experiment_2/sensitivity.csv) · [面向證據覆蓋](../output/statistics/experiment_2/aspect_coverage.csv)

### 6.3 七面向對推薦名次的影響

固定三模型、20 組需求、候選池和人工評分，將每個面向的權重逐一設為 0，其餘權重依原公式正規化。先驗證每個模型的完整權重排序逐案與保存排名相同，再比較平均絕對名次位移、Top 5 替換數、第一名更動比率與 nDCG@5 變化。

| 模型 | 平均名次位移最大的面向 | 移除後 nDCG@5 掉最多的面向 |
| --- | --- | --- |
| TF-IDF | 設施，0.59 名 | 設施，−0.0207 |
| 凍結 BERT | 清潔，0.93 名 | 設施，−0.0185 |
| 微調 BERT | 清潔，0.96 名 | 安靜，−0.0301 |

微調 BERT 移除安靜度後，20 案中有 12 案更換第一名。名次位移衡量順位變動，nDCG 變化則衡量變動對原人工相關性的影響。個別面向結果取決於現有權重、候選房源和評論覆蓋率，例如 Wi-Fi 對名次位移通常較小，資料中的 Wi-Fi 證據也相對少。這是逐項移除的敏感度分析，面向共同變動或重疊的效果未在此估計。 [全部七面向結果](../output/statistics/experiment_2/ablation_summary.csv) · [比較圖](../output/statistics/experiment_2/ablation_effects.png)
