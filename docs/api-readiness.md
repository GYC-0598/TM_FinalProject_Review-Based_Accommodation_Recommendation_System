# Demo 與 FastAPI 介面

前端以原生 HTML、CSS、JavaScript 實作，由 `webapp.main:app` 同時提供頁面、靜態資產及 API。使用者可在住宿推薦與評論分析各自選擇 TF-IDF、凍結 BERT 或微調 BERT。從專案根目錄啟動：

```powershell
& .venv/Scripts/python.exe -m pip install -r requirements_web.txt
& .venv/Scripts/python.exe -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000
```

| 入口 | 請求與回應 |
| --- | --- |
| `GET /api/config` | 面向、四類情緒與各模型的本機可用狀態 |
| `POST /api/recommendations` | 接受 `model`、`weights`、選填 `limit`，回傳名次、加權分數、房源資訊及七面向的分數與證據數 |
| `POST /api/analyze` | 接受 `model` 與 `text`，回傳七面向的最高分標籤及四類原始模型分數 |
| `GET /api/experiments` | 讀取保存的 TRABL 指標、Airbnb NDCG 與成對比較 |

模型 ID 為 `bert`、`bert_frozen`、`tfidf`。排序接受七個 0–5 的有限數值，至少一個權重大於零；名次同分時按房源 ID 排序。排序只讀取現有房源特徵，首次評論推論才載入本機模型並快取。英文評論可輸入 1–600 字元，BERT 沿用模型的 token 上限。預測分數未校準，房源樣本也不含即時價格或可訂日期。

推薦 API 和離線排名共用加權公式，API 提供七面向的歷史房源分數。評論 API 則把輸入當作一段評論，對七面向各回傳四類模型分數，與推薦分數的意義不同。CLI 既有的逐句／房源彙整格式見 [JSON 範例](../output/examples/demo_contract.md)。

完整請求 schema 可在 [Swagger UI](http://127.0.0.1:8000/docs) 查看。
