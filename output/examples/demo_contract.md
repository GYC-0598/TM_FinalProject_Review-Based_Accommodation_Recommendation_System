# ABSA Model JSON I/O (for FastAPI demo integration)

- Input: `demo_input.json`
- Actual working CPU baseline output: `demo_output_tfidf.json`

## Input request

```json
{
  "aspects": ["Cleanliness", "Quietness", "Location"],
  "reviews": [
    {"review_id": "r001", "listing_id": "A101", "text": "The apartment was clean but noisy at night."}
  ]
}
```

`aspects` is optional; omitted = all seven aspects. `listing_id` is optional (without it, there is no listing-level summary). The program accepts multiple reviews.

## Output fields (shortened example, values for format illustration ONLY)

```json
{
  "model": {"backend": "bert", "model_dir": "output/models/bert"},
  "aspects": ["Cleanliness", "Quietness", "Location"],
  "class_labels": ["Not Mentioned", "Negative", "Neutral", "Positive"],
  "reviews": [{
    "review_id": "r001",
    "listing_id": "A101",
    "text": "The apartment was clean but noisy at night.",
    "sentences": [{
      "text": "The apartment was clean but noisy at night.",
      "aspects": {
        "Cleanliness": {
          "label": "Positive",
          "confidence": 0.87,
          "probabilities": {
            "Not Mentioned": 0.03, "Negative": 0.06, "Neutral": 0.04, "Positive": 0.87
          }
        }
      }
    }],
    "aspects": {
      "Cleanliness": {
        "label": "Positive",
        "sentence_counts": {"Positive": 1},
        "smoothed_positive_rate": 0.6667
      }
    }
  }],
  "listing_profiles": [{
    "listing_id": "A101",
    "review_count": 1,
    "aspects": {
      "Cleanliness": {
        "positive": 1, "negative": 0, "neutral": 0,
        "not_mentioned": 0, "opinion_count": 1,
        "smoothed_positive_rate": 0.6667
      }
    }
  }]
}
```

This shortened example omits other keys/aspects; full runnable output is in `demo_output_tfidf.json`. Displayed probabilities above are **illustrations**, not measurements. Trained BERT output is only produced after running the BERT trainer.

For larger Airbnb datasets, run inference offline in batches and precompute `listing_profiles` to avoid re-evaluating thousands of reviews on each user request. The front end should query saved feature profiles, not call BERT for every ranking request.
