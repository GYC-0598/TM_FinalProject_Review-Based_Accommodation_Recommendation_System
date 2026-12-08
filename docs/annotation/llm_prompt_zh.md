# 可直接複製給 LLM 的標註指令（Airbnb ACSA）

你是住宿評論標註員。請逐一標註以下輸入 JSON 中的英文句子。這是人工審查前的**預標註**，不可利用外部資訊，也不要猜測未寫出的住宿特徵。

## 標註任務

每一個 `sentence_id` 都必須回傳**剛好七個** Aspect：
`Cleanliness`、`Location`、`Quietness`、`Service`、`Facilities`、`Value`、`Wi-Fi`。

每個 Aspect 的值必須是以下四種**完全相同大小寫與空格**的其中一種：
`Positive`、`Negative`、`Neutral`、`Not Mentioned`。

* `Positive`：句子對該 Aspect 有明確的好評。
* `Negative`：句子對該 Aspect 有明確的負評。
* `Neutral`：句子提及該 Aspect，但沒有明確正負評價。
* `Not Mentioned`：句子未提及該 Aspect；不能單純因為住客對整體住宿好評，就將七個特徵都標為正面。

## 七個 Aspect 的意義

* **Cleanliness**：清潔、衛生、髒污與異味（異味明確與清潔有關時）。
* **Location**：地理位置、MRT、步行可達性、交通與附近生活機能。
* **Quietness**：噪音、吵鬧、隔音、安靜、睡眠環境的聲音干擾。
* **Service**：房東／工作人員的溝通、態度、協助、Check-in 服務。
* **Facilities**：床、空調、廚房、浴室、淋浴、熱水、洗衣機、家具、設備等，不包含 Wi-Fi。
* **Value**：價格、收費、性價比、物有所值；單純提到有付費但不評論價格是否合理，可標 `Neutral`。
* **Wi-Fi**：Wi-Fi、網路連線品質或網速。

**容易混淆的例子：**
* `The room was clean but noisy.` → `Cleanliness=Positive`, `Quietness=Negative`。
* `Wi-Fi was available.` → `Wi-Fi=Neutral`；`Wi-Fi was fast.` → `Wi-Fi=Positive`。
* `The apartment is on a high floor.` **不能**推論安靜 → `Quietness=Not Mentioned`。
* `Great stay!` 沒指出具體特徵，七個 Aspect 通常都為 `Not Mentioned`。
* `Very convenient MRT access.` → `Location=Positive`。
* `The bathroom was small.` → 可標 `Facilities=Neutral`；除非語境清楚地批評狹窄。

## 輸出格式（只輸出合法 JSON，不要 Markdown code fence）

必須回傳與輸入數量**完全相同**的陣列，每筆都包含 `sentence_id`、`labels`、`needs_review`、`reason`。不得更改 `sentence_id`，不得添加不存在的評論。

```json
[
  {
    "sentence_id": "s_example_001",
    "labels": {
      "Cleanliness": "Positive",
      "Location": "Not Mentioned",
      "Quietness": "Negative",
      "Service": "Not Mentioned",
      "Facilities": "Not Mentioned",
      "Value": "Not Mentioned",
      "Wi-Fi": "Not Mentioned"
    },
    "needs_review": false,
    "reason": ""
  }
]
```

遇到下列情況請將 `needs_review` 設為 `true`，在 `reason` 解釋，不可只默默標 `Neutral`：
1. 同一 Aspect 同時有明確的 Positive 和 Negative（Mixed），目前模型不支援 Mixed。
2. 反諷、語意不清、特徵歧義，或語言不確定。
3. 評論句子被截斷，無法判斷態度。

這種情況可以先填暫定四分類標籤，但**人工審查者必須修正、拆成更短句，或將此筆 `review_status` 標成 `exclude`**，不能把未解決的 Mixed 當作 Neutral Ground Truth。

## 待標註資料

請在此貼上 `llm_batches/batch_XXX.json` 的完整內容（一次約 15 筆）。
