# 專案協作規則

- 從 repo 根目錄以 `python -m 套件.模組` 執行，預設資料路徑相對於根目錄。入口與目前狀態見 [README.md](README.md)。
- `absa/` 管理分類模型，`annotation/` 管理 Airbnb 句子標註，`recommendation/` 管理房源特徵與排序，`evaluation/` 管理分類與排名評估。
- 重跑實驗時用獨立目錄保存輸出，保留既有模型產物、人工標註、候選集合及評估結果。房源與評論 ID 以字串處理。
- Airbnb 分類評估只讀取人工確認的 `verified` 句子，分開報告 random 和 challenge。推薦 NDCG 使用所有方法共用、完整評分的固定候選集合。
- 保存實驗使用的資料版本、標註尺度、模型版本、參數及 seed。後續工作見 [TODO.md](TODO.md)，整合現況見 [介面檢查](docs/api-readiness.md)。
