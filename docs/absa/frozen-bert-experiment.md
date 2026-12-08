# 原始 BERT 凍結對照

`bert_frozen` 以原始 `google-bert/bert-base-uncased` 的 encoder 與 pooler 取得「評論片段、面向」的固定表示。頭部為四類 multinomial logistic regression，從 TRABL Hotel 訓練切分估計係數，從驗證切分選擇 (C)，四類 Macro-F1 最高者入選。最後把線性頭匯出到標準 BERT sequence-classification checkpoint，沿用既有的評論推論與房源特徵契約。

這次使用的原始模型 revision 是 `86b5e0934494bd15c9632b12f734a8a67f723594`。下載原始模型權重、設定與 tokenizer 至 `output/models/bert_base/`，並將 revision 放在該資料夾的 `source_revision.txt`。[原始 BERT checkpoint](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)

## 重跑方式

從 repo 根目錄執行。比較程式預設讀取 repo 保存的微調 BERT TRABL 指標，以及用已還原 checkpoint 重算並驗證過的 Airbnb 特徵。這兩個來源可用參數更換。

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& .venv/Scripts/python.exe -m absa.train_absa --backend bert_frozen --model-name output/models/bert_base --batch-size 64 --output-dir output/reproduction/frozen_bert
& .venv/Scripts/python.exe -m evaluation.compare_bert
```

兩組使用相同的 TRABL Hotel 切分、seed 42 的 `Not Mentioned` 配對抽樣、七面向、四類標籤與 192 token 上限。推薦比較固定使用 1,200 則 Airbnb 評論、相同權重與 200 組人工評分配對，報告 NDCG@5、NDCG@10 與成對 Bootstrap 區間。此比較衡量「凍結 encoder＋獨立擬合線性頭」和「整個 BERT 微調」兩套訓練方案，頭部最佳化也有所不同。Airbnb 句子級比較需正式的人工 `airbnb_gold.csv`。

## TRABL 測試結果

| 指標 | 凍結 BERT | 微調 BERT |
| --- | ---: | ---: |
| 四分類 Macro-F1 | 0.5567 | 0.6556 |
| 三種情緒類別 Macro-F1 | 0.4240 | 0.5480 |
| 面向提及 F1 | 0.7146 | 0.8635 |
| Accuracy | 0.9140 | 0.9578 |

以驗證集 Macro-F1 選出 `C=10`。線性頭的 L-BFGS 達到 2,000 次迭代上限，該組仍用所得係數完成獨立測試。模型存檔後，199 個 encoder 與 pooler 張量逐一比對，全部與原始 checkpoint 相同。凍結版的逐面向結果、混淆矩陣及選參紀錄位於 [實驗輸出](../../output/reproduction/frozen_bert/)。

## Airbnb 離線推薦結果

| 指標 | 凍結 BERT | 微調 BERT | 微調減凍結 | 成對 Bootstrap 95% CI |
| --- | ---: | ---: | ---: | --- |
| NDCG@5 | 0.8723 | 0.9033 | +0.0310 | −0.0064 至 0.0727 |
| NDCG@10 | 0.9419 | 0.9515 | +0.0096 | −0.0124 至 0.0337 |

凍結版由 35,609 組評論／面向配對產生 100 間房源的特徵。兩種方法各排序相同的 200 組候選，微調版的 200 筆排名與上次重跑完全相同。微調版在兩個 K 的平均 NDCG 都較高，兩個成對信賴區間均包含 0。 [逐案例結果](../../output/reproduction/frozen_bert/ndcg_by_case.csv) · [成對比較](../../output/reproduction/frozen_bert/ndcg_pairwise_comparison.csv)
