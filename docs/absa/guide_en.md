# TRABL Hotel ABSA: BERT Fine-Tuning, TF-IDF Baseline, and Demo JSON Interface

> Historical guide. See the [current repository README](../../README.md) for layout, status and entry points. All commands run from the repository root.

An **Aspect Category Sentiment Analysis (ACSA)** pipeline trained on the Hotel subset of the **TRABL** dataset. Given an English accommodation-review snippet and an aspect category, the model predicts one of four labels:

- `Not Mentioned`
- `Negative`
- `Neutral`
- `Positive`

The project includes a **TF-IDF + Logistic Regression baseline**, a **fine-tunable BERT classifier**, evaluation reports, and a JSON inference interface for future FastAPI or recommendation-system integration.

> **Scope:** This project trains an **ABSA/ACSA classifier**, **not a recommendation-ranking model**. Its `listing_profiles` output can later be combined with user preferences, accommodation metadata, filters, and a separate ranking algorithm to build an accommodation recommender.

## 1. Project Structure

```text
project/
├── README.md                     # English documentation
├── README_zh.md                  # Traditional Chinese documentation
├── train_absa.py                 # Train and evaluate TF-IDF or BERT
├── predict_absa.py               # Review-level and listing-level inference
├── absa_common.py                # Data parsing, aspect mapping, evaluation
├── requirements.txt
├── data/
│   ├── train.jsonl               # train.json is also supported
│   ├── val.jsonl                 # val.json is also supported
│   └── test.jsonl                # test.json is also supported
└── output/
    ├── examples/
    │   ├── demo_input.json
    │   ├── demo_output_tfidf.json
    │   └── demo_contract.md
    ├── dataset_summary.json
    ├── models/
    │   ├── tfidf/
    │   │   ├── model.joblib
    │   │   └── model_meta.json
    │   └── bert/                 # Created after BERT training
    │       ├── config.json
    │       ├── model.safetensors
    │       └── tokenizer files ...
    ├── metrics_tfidf.json
    ├── metrics_bert.json          # Created after BERT training
    ├── confusion_matrix_tfidf.csv
    ├── confusion_matrix_bert.csv
    ├── train_history_bert.json
    └── predictions.json
```

Training data is read from `./data/` by default. Models, metrics, and prediction artifacts are written to `./output/` by default. Both line-delimited JSON (`.jsonl`) and supported JSON representations (`.json`) are accepted for the dataset splits.

## 2. Environment Setup

**Requirements:** Python 3.10+ is recommended, with a compatible PyTorch and Transformers installation.

```bash
python -m pip install -r requirements.txt
```

For **GPU training**, install a CUDA-enabled build of PyTorch compatible with your NVIDIA driver, following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). A CPU build can also run the code, but BERT fine-tuning is considerably slower.

Verify CUDA availability:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The first BERT run downloads the `bert-base-uncased` checkpoint from Hugging Face unless it is already cached. You may supply a local or alternative compatible checkpoint with `--model-name`.

## 3. Training

Run these commands **from the project root**.

### 3.1 TF-IDF + Logistic Regression baseline

```bash
python -m absa.train_absa --backend tfidf
```

This trains a CPU-friendly reference model and writes, among other files:

- `output/models/tfidf/model.joblib`
- `output/metrics_tfidf.json`
- `output/confusion_matrix_tfidf.csv`

### 3.2 BERT fine-tuning

```bash
python -m absa.train_absa --backend bert --model-name bert-base-uncased --epochs 3 --batch-size 16
```

For a GPU with limited VRAM, reduce the batch size and use gradient accumulation:

```bash
python -m absa.train_absa --backend bert --epochs 3 --batch-size 8 --grad-accum 2 --max-length 128
```

BERT training automatically selects `cuda` if CUDA is available, otherwise `mps` if available, otherwise `cpu`. Look for `Training device: cuda` in the console output to confirm CUDA use. The best checkpoint is selected using **validation four-class Macro-F1**, then evaluated on the test split.

Other useful options (see `python -m absa.train_absa --help`):

| Argument | Default | Purpose |
| --- | --- | --- |
| `--data-dir` | `./data` | Directory containing the three dataset splits |
| `--output-dir` | `./output` | Model and metrics directory |
| `--backend` | `bert` | `bert` or `tfidf` |
| `--epochs` | `3` | Number of BERT training epochs |
| `--batch-size` | `16` | Batch size |
| `--grad-accum` | `1` | Gradient accumulation steps |
| `--learning-rate` | `2e-5` | BERT learning rate |
| `--max-length` | `192` | Maximum tokenized sequence length |
| `--train-neg-per-snippet` | `2` | Synthetic `Not Mentioned` samples per training snippet |
| `--annotator` | `1` | TRABL annotator (1 or 2) |
| `--seed` | `42` | Random seed |

## 4. How the TRABL Data Is Prepared

1. **Hotel-only filtering:** Keep source IDs whose `id_source` starts with `hotels:`; exclude Attractions and Destinations.
2. **Annotator selection:** TRABL may provide annotations from two annotators for a review. By default, use **annotator 1** instead of counting both as independent reviews.
3. **Label parsing:** The original `label` field contains a Python-style serialized list. Parse it with `ast.literal_eval`, **not** `eval`.
4. **Snippet-level training:** Use annotated `snippet` text rather than assigning a snippet's sentiment to an entire multi-sentence review.
5. **Aspect normalization:** Map fine-grained source categories to seven accommodation aspects:

   `Cleanliness`, `Location`, `Quietness`, `Service`, `Facilities`, `Value`, `Wi-Fi`.

   The mapping is defined in `absa_common.py`. Source categories that are not mapped are not used to create positive aspect labels.
6. **Conflict handling:** When a snippet has conflicting positive and negative annotations for the same normalized aspect, omit that pair; the current four-class target cannot encode mixed sentiment.
7. **Weak negative generation:** For aspects not annotated in a snippet, synthesize `Not Mentioned` labels. This assumes source annotations cover the relevant aspect mentions and **may introduce label noise**.
8. **Class balance and splits:** Training uses at most two synthetic negatives per snippet by default. Validation and test use all eligible aspects. The original TRABL split boundaries are preserved and overlapping Hotel source review IDs across splits are checked.

The model is **category-conditioned sentiment classification**. It does **not** extract arbitrary aspect terms or opinion spans from free text. To recognize an aspect, inference tests each of the requested predefined categories.

## 5. Evaluation Outputs

Training writes `metrics_<backend>.json` and `confusion_matrix_<backend>.csv` under `output/`.

The metrics include:

- Four-class Macro-F1 and Accuracy;
- Mention detection (mentioned vs. `Not Mentioned`) Precision, Recall, and F1;
- Three-class sentiment Macro-F1 for mentioned aspects;
- Per-aspect performance;
- Confusion matrices.

Pay special attention to class imbalance, rare aspects such as `Wi-Fi`, and the difference between **weakly synthesized `Not Mentioned` labels** and manually verified gold labels. Strong Hotel-domain scores do not automatically establish performance on Airbnb reviews. A separate, human-verified Airbnb test set is recommended for cross-domain evaluation.

## 6. JSON Inference Interface (for a FastAPI Demo)

### 6.1 Input

Example file: `output/examples/demo_input.json`.

```json
{
  "aspects": ["Cleanliness", "Quietness", "Service"],
  "reviews": [
    {
      "review_id": "r001",
      "listing_id": "A101",
      "text": "The room was clean but noisy at night."
    },
    {
      "review_id": "r002",
      "listing_id": "B202",
      "text": "The host was friendly."
    }
  ]
}
```

- `reviews` is required and can contain multiple reviews.
- `aspects` is optional. When omitted, all seven predefined aspects are evaluated.
- `review_id` is optional; an identifier will be generated if absent.
- `listing_id` is optional and can be a string or integer. Listing-level aggregation is generated only for reviews that have a `listing_id`.
- The input must contain **English review text** for the intended training domain.

### 6.2 Run inference

Use the bundled TF-IDF baseline:

```bash
python -m absa.predict_absa --backend tfidf --input ./output/examples/demo_input.json --output ./output/predictions_tfidf.json
```

After completing BERT training:

```bash
python -m absa.predict_absa --backend bert --input ./output/examples/demo_input.json --output ./output/predictions_bert.json
```

Run `python -m absa.predict_absa --help` for `--model-dir`, `--batch-size`, `--max-length`, and `--no-sentence-split` options.

### 6.3 Output structure

The output JSON contains:

| Field | Meaning |
| --- | --- |
| `model` | Backend and model directory |
| `aspects` | Requested aspect categories |
| `class_labels` | The four trained labels |
| `reviews[].sentences[].aspects[aspect]` | Per-sentence predicted `label`, `confidence`, and `probabilities` |
| `reviews[].aspects[aspect]` | Review-level aggregated label and counts |
| `listing_profiles[].aspects[aspect]` | Per-listing sentiment counts and a smoothed positive rate |

Example of an **illustrative excerpt** (not an actual model prediction):

```json
{
  "reviews": [
    {
      "review_id": "r001",
      "listing_id": "A101",
      "aspects": {
        "Cleanliness": {
          "label": "Positive",
          "sentence_counts": {"Positive": 1},
          "smoothed_positive_rate": 0.6667
        }
      }
    }
  ],
  "listing_profiles": [
    {
      "listing_id": "A101",
      "review_count": 1,
      "aspects": {
        "Cleanliness": {
          "positive": 1,
          "negative": 0,
          "neutral": 0,
          "not_mentioned": 0,
          "opinion_count": 1,
          "smoothed_positive_rate": 0.6667
        }
      }
    }
  ]
}
```

The snippet omits other output fields and aspects. The complete output schema is documented in `output/examples/demo_contract.md`; `output/examples/demo_output_tfidf.json` is a **real inference result from the bundled TF-IDF model**.

**Aggregation rules and cautions:**

- Per-sentence predictions have four labels. Review-level aggregation can additionally return `Mixed` when the same aspect receives both positive and negative sentence-level predictions. `Mixed` is **not** a fifth training class.
- Listing profiles count sentence-level predictions per aspect, not necessarily unique reviews mentioning each aspect.
- `smoothed_positive_rate = (positive + 1) / (positive + negative + 2)` if there is at least one positive or negative opinion; otherwise it is `null`. This is a heuristic, **not** a calibrated accommodation quality score.
- `confidence` is the model's output score, not necessarily a calibrated probability.
- `Not Mentioned` or missing evidence must **not** be interpreted as a negative review.
- The default sentence splitter uses simple English punctuation. Very long inputs are truncated according to `--max-length`.

## 7. Integration with an Accommodation Recommendation System

A practical downstream pipeline is:

```text
TRABL Hotel annotations
        |
Train ABSA / ACSA classifier
        |
Run inference on accommodation reviews
        |
Aggregate predictions by listing_id
        |
Build accommodation feature profiles
        |
Extract user preferences + filter candidates
        |
Rank accommodations (a separate component)
        |
Evaluate ranking with human relevance labels (e.g., NDCG@5)
```

For a FastAPI application, **load the predictor once** at service startup and reuse it for inference. For large collections of accommodation reviews, run batch inference offline and cache `listing_profiles` rather than processing thousands of reviews on every user query.

For recommendation evaluation, compare the proposed feature-based ranking with baselines such as **Overall Rating** and **TF-IDF similarity** on the same candidate set, using independently assigned relevance judgments. **ABSA F1 evaluates the classifier; NDCG@5 evaluates the recommender.** These are different tasks and should be reported separately.

## 8. Limitations and Troubleshooting

- **CPU-only PyTorch:** If the console says `Training device: cpu`, check `torch.cuda.is_available()` and install a CUDA-compatible PyTorch build for your GPU.
- **Tokenizer Unicode errors:** Certain serialized TRABL annotations may contain UTF-16 surrogate pairs (for example, escaped emoji). If a fast tokenizer raises `TypeError: TextInputSequence must be str` despite string input, check whether your `absa_common.py` has a surrogate-pair normalization step. Such errors must be fixed in the text preparation pipeline rather than by blindly converting every value with `str()`.
- **Not Mentioned is weak supervision:** The label is inferred from missing annotations rather than manually confirmed absence. It can bias training and evaluation.
- **Coarse aspect categories:** Broad categories such as `Facilities` cannot reliably answer highly specific preferences (e.g., floor number or the availability of a washing machine) without additional attributes.
- **Model availability:** The bundled TF-IDF example output comes from actual CPU inference. BERT checkpoints and scores only become available **after you successfully run BERT fine-tuning** on your machine or another suitable environment.

For the Chinese version, see [`README_zh.md`](guide_zh.md).
