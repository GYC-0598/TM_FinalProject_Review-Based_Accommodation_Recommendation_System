# Airbnb Accommodation Recommendation — Offline Ranking Experiment

> Historical guide. See the [current repository README](../../README.md) for layout, status and entry points. All commands run from the repository root.

This package prepares real Taipei Inside Airbnb reviews and listings for a controlled offline comparison of **three ranking strategies**:

1. **Rating** — rank by the overall `review_scores_rating` (no preference personalization).
2. **TF-IDF ABSA** — classify each `(review sentence, aspect)` using the previously trained TF-IDF + Logistic Regression classifier; aggregate per listing and rank according to user preference weights.
3. **BERT ABSA** — identical pipeline but using your previously fine-tuned BERT classifier.

**Important:** Rating/TF-IDF ranking files are generated and checked; **BERT rankings and NDCG scores are not yet actual experiment results**. BERT model weights and genuine human relevance labels are not supplied. Do not fill gold ratings with machine predictions.

## 1. Copy this project into your existing repository

Place these Python scripts in the repository root, next to `train_absa.py` if you use the earlier project. Your trained models must remain in their existing paths:

```text
FinalProject/
├── train_absa.py                        # your existing training code (not included)
├── predict_absa.py                      # your existing inference code (optional)
├── prepare_recommendation_data.py       # new
├── recommendation_common.py            # new
├── build_absa_profiles.py              # new
├── rank_recommendations.py             # new
├── merge_human_evaluations.py          # new
├── evaluate_ndcg.py                    # new
├── requirements_recommendation.txt     # new
├── data/
│   ├── listings.csv.gz                 # YOU supply; same Taipei snapshot as reviews
│   └── reviews.csv                     # YOU supply; detailed comments, NOT the summary file
└── output/
    ├── models/
    │   ├── tfidf/model.joblib          # trained TF-IDF model from previous project
    │   └── bert/                       # trained BERT model + tokenizer, when ready
    └── recommendation/                 # all new CSVs, JSON and metrics live here
```

You can simply copy the **entire** `output/recommendation/` directory supplied in this ZIP into your repository. It already contains the selected Taipei data, human-evaluation assignments, and a real TF-IDF ABSA profile/ranking. Do **not** copy the prior model's `train.jsonl` etc. into this ranking directory.

### Install

```powershell
pip install -r requirements_recommendation.txt
```

The repository's main `requirements.txt` can also be used if all packages are present. For GPU PyTorch, install the appropriate CUDA-enabled build from the official PyTorch website for your driver, rather than assuming `pip install torch` will choose CUDA.

## 2. Understand the prepared datasets

These **real** Taipei records were prepared from your uploaded `listings.csv.gz` and `reviews.csv`:

| File in `output/recommendation/` | Purpose |
|---|---|
| `dataset_manifest.json` | Row counts, source scrape IDs, fixed seed, language-filter/sampling notes |
| `selected_listings.csv` | 100 selected listings, including **overall rating (model-only)**, metadata and raw price |
| `selected_reviews.csv` | 1,200 selected English-heuristic reviews, 12 per listing, keyed by `listing_id` + `review_id` |
| `model_input.jsonl` | Same selected review text, one JSON record per line; for data interchange |
| `preference_cases.csv` | 20 fixed preference cases + weights for the seven ABSA aspects |
| `evaluation_candidates.csv` | 10 **pre-fixed** candidate listings per case: 200 `case_id × listing_id` pairs |
| `human_evaluation_A.xlsx` / `.csv` | Blinded annotator A sheet (120 pairs) |
| `human_evaluation_B.xlsx` / `.csv` | Blinded annotator B sheet (120 pairs) |
| `human_evaluation_all_blank.csv` | All 200 pairs if you want to customize assignments |
| `profiles_tfidf.csv` | **Actually generated** TF-IDF ACSA scores per listing |
| `profiles_tfidf_manifest.json` | Describes sentiment counts and score smoothing |
| `recommendation_rankings.csv` | **Actually generated** Rating and TF-IDF ABSA ranks, all 10 per case |
| `recommendation_top5.csv` | Top 5 from those two methods (fixed evaluation pools) |
| `recommendation_rankings_all.csv` / `recommendation_top5_all.csv` | Optional demo rankings across all 100 selected listings |

There are **20 preference cases × 10 listings = 200 unique evaluation pairs**. A and B each rate 120 pairs. Cases `01`, `02`, `11`, `12` are intentionally **double-rated** by both people (40 overlaps); do not concatenate the sheets to make a 240-row gold file.

### Source and limitations

- The source scrape is `20260928021031` (Taipei, late September 2026). It is a **historical snapshot**, not real-time Airbnb availability.
- The selection is **deterministic**, with seed `20261201`, and uses no ABSA model predictions or human preference scores.
- Reviews passed an ASCII/English-keyword **heuristic**, not a validated language identification model; minor language/noise errors may remain. Read source text during human evaluation.
- Airbnb prices were parsed numerically from their source strings; **currency/unit is not independently verified**, and no currency conversion is performed.
- 100 listings are stratified approximately 15 low / 35 medium / 50 high by rating, and all have at least 12 English-filtered reviews and an overall rating. This intentionally broadens score diversity; **the evaluation is not representative of all Taipei Airbnb listings**.
- Historical reviews are sampled from different dates; the selection includes newer and older comments. Each rating should be based on the **same 12 selected review texts** shown to the model, not on today's listing page.
- If you plan to publish the CSVs publicly, review the upstream dataset terms and the privacy implications of reposting review text. Consider a private repository or exclude review-text files from Git.
- Airbnb's long listing IDs may exceed 15 digits: **do not double-click-edit-save the CSV in Excel without importing `listing_id` as Text**. Prefer the provided `.xlsx` reviewer files, which preserve IDs as strings.

## 3. (Optional) Regenerate the sample from your local raw files

The ZIP already contains the outputs. Re-running is **not required** unless you want to change selection parameters.

```powershell
python -m recommendation.prepare_recommendation_data --listings ./data/listings.csv.gz --reviews ./data/reviews.csv
```

Optional: if your separate ABSA Gold annotation CSV exists, exclude its `review_id` values from ranking inference:

```powershell
python -m recommendation.prepare_recommendation_data --exclude-annotation ./output/annotation/airbnb_annotation_template.csv
```

**Do not regenerate data after humans start labeling unless you also regenerate/reassign the corresponding human sheets**. All results must refer to the same fixed candidate pools.

## 4. Run ABSA inference and assemble listing profiles

The model's task is **aspect-category sentiment classification**: `(text, aspect) -> Positive / Negative / Neutral / Not Mentioned`. Each review is split into sentences; all seven aspects are classified for each sentence. The resulting sentiment counts are aggregated for each listing.

**TF-IDF + Logistic Regression (already run once for the included outputs):**

```powershell
python -m recommendation.build_absa_profiles --backend tfidf
```

**BERT (run locally when your trained BERT is present):**

```powershell
python -m recommendation.build_absa_profiles --backend bert --batch-size 8 --pair-chunk 128
```

If model files are not in the default locations, pass `--model-dir <path>`.

> The model directory for BERT must contain the saved Hugging Face model, config and tokenizer files. CUDA is used automatically when available; the script prints the chosen device. The `transformers` library is only needed for BERT. Inference for this sample involves approximately 35,609 `(sentence,aspect)` pairs, so a GPU is helpful.

### Profile score formula

For each listing/aspect, let `P` and `N` be numbers of sentences predicted Positive and Negative, respectively. The exploratory score is:

\[
S_{i,a} = \frac{P+2}{P+N+4}.
\]

This is a smoothed sentiment score, **not** a validated probability of user satisfaction. It shrinks low-evidence scores toward 0.5; if no aspect-specific opinions are observed, the score is 0.5 with `opinion_count=0`. Human readers should not interpret such a missing-evidence score as an actual neutral guest opinion. Neutral and Not Mentioned counts are saved separately.

For user preference case `q`, rank each candidate using the **same** weighted ranking formula for both ABSA classifiers:

\[
\text{Score}(i,q)=\frac{\sum_a w_{q,a} S_{i,a}}{\sum_a w_{q,a}}.
\]

The rating method uses overall Airbnb rating divided by 5 to sort, ignoring the preference weights. All methods rank the **same fixed candidate pool** for each case.

## 5. Generate rankings

First, without BERT:

```powershell
python -m recommendation.rank_recommendations --methods rating tfidf
```

After BERT inference:

```powershell
python -m recommendation.rank_recommendations --methods rating tfidf bert
```

This rewrites `recommendation_rankings.csv` and `recommendation_top5.csv` with three methods, using each case's **10 fixed evaluation candidates**. It does not generate ground truth.

**For a demo that ranks ALL 100 selected listings (NOT the NDCG evaluation pool):**

```powershell
python -m recommendation.rank_recommendations --methods rating tfidf bert --scope all
```

This creates separate `recommendation_rankings_all.csv` and `recommendation_top5_all.csv`. Do **not** use these for `evaluate_ndcg.py`, because the independent human judgments cover only the fixed 10 candidates per case.

## 6. Give the two human annotators their tasks

- A opens **`human_evaluation_A.xlsx`**; B opens **`human_evaluation_B.xlsx`**.
- Read each preference case and **all review text** under `review_evidence` for the listing. Do not look at overall ratings, model-generated aspect scores, or any ranking results.
- Enter **`relevance` = 0, 1, 2, or 3**: irrelevant, partially relevant, mostly relevant, highly relevant *for that particular preference case*.
- Enter your reviewer ID in `reviewer`; optional notes are useful when the evidence is ambiguous.
- Every `case_id × listing_id` row on each assigned sheet needs one label; overlapping rows are intentional.
- Save each workbook first, then export **only the `Review Cases` tab** to UTF-8 CSV, keeping all original column names and **listing_id as Text**. Replace `human_evaluation_A.csv` or `human_evaluation_B.csv` after verifying the exported IDs have not been changed.

There is **no AI-generated relevance ground truth** in the provided files. Model-based pseudo-labeling must not be used as the NDCG answer key.

### Combine human sheets

```powershell
python -m evaluation.merge_human_evaluations
```

This checks all 200 candidate pairs, validates integer 0–3 labels, combines the 40 double-rated pairs by mean, and outputs:

- `relevance_labels.csv` — independent human relevance labels for ranking evaluation.
- `human_evaluation_stats.json` — agreement and label counts.
- `human_disagreements.csv` — pairs with 2+ points disagreement, if any. Such disagreements **must be resolved in the human sheets** before `relevance_labels.csv` is produced.

If any rating is missing or an ID was corrupted by Excel, the script stops instead of making up scores.

## 7. Evaluate NDCG@5 and NDCG@10

Once **(a)** ranking files are available for desired methods and **(b)** the independent human `relevance_labels.csv` exists:

```powershell
python -m evaluation.evaluate_ndcg --k 5 10
```

Outputs:

- `ndcg_by_case.csv`: each preference case × method × K.
- `ndcg_summary.csv`: mean, standard deviation and number of cases.
- `ndcg_pairwise_comparison.csv`: method-pair differences, paired-bootstrap confidence intervals, exploratory Wilcoxon signed-rank p-values.
- `ndcg_evaluation_notes.json`: limitations.

Optionally create a report-ready figure after NDCG is computed:

```powershell
python -m evaluation.plot_ndcg --k 5
```

This writes `ndcg_comparison_k5.png` with bootstrap confidence intervals.

The metrics are computed from **complete human judgments over the same 10 fixed candidate listings** for every method, not by assuming unlabeled accommodations have relevance zero. Note that repeated candidate listings across cases reduce independence; treat statistical p-values as exploratory.

## 8. The two independent evaluation tasks

**ABSA F1:** separate `airbnb_gold.csv` (250 sentence-level human-verified ACSA labels), evaluated with your earlier `evaluate_airbnb_gold.py`; this measures **sentence/aspect classification**, not recommendation quality.

**Recommendation NDCG:** these new `human_evaluation_A/B` sheets, evaluated with `merge_human_evaluations.py` and `evaluate_ndcg.py`; this measures **preference-dependent accommodation ranking**.

They should **not** be mixed or substituted for each other.

## 9. Model data contract (for demo / later API)

- `model_input.jsonl`: one line per review, with `listing_id`, `review_id`, `text`.
- `preference_cases.csv`: `case_id`, `preference_text`, and `weight_<aspect>` for all seven aspects.
- `profiles_tfidf.csv` / `profiles_bert.csv`: one row per listing; for each aspect, positive/negative/neutral/not-mentioned counts, opinion count, and `*_score`.
- `recommendation_rankings.csv`: `case_id`, `method`, `rank`, `listing_id`, `score`, `rating`, `name` (contains **model outputs**; never show this sheet during human labeling).

The previously supplied `predict_absa.py` expects a **single JSON request** `{"reviews":[...]}` rather than the batch-oriented `model_input.jsonl` file. The recommendation scripts read `selected_reviews.csv` directly, so no JSON conversion is necessary for this experiment.

## 10. Testing status

- Raw source alignment: confirmed `listing_id` matches across detailed listings and reviews.
- Sample selection: **100 listings, 1,200 selected reviews, 20 × 10 evaluation pairs**.
- Real previous TF-IDF model: **inference completed over 35,609 sentence–aspect pairs**.
- Rating and TF-IDF ranking: **generated** for all 20 cases.
- BERT: inference script ready, **weights not available in this runtime**; run it on your computer.
- Human ratings and real NDCG: **pending human annotation**; no NDCG values are claimed.
