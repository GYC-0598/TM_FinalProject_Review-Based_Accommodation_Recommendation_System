"""Load the saved profiles and experiment outputs used by the demo."""
import csv
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from recommendation.recommendation_common import ASPECTS, SCORE_COLS, weighted_profile_score

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
RECOMMENDATION = OUTPUT / "recommendation"
REPRODUCTIONS = OUTPUT / "reproduction"
FROZEN = REPRODUCTIONS / "frozen_bert"
DRIVE_RUN = REPRODUCTIONS / "drive_models"
MODEL_DIRS = {
    "bert": OUTPUT / "models" / "bert",
    "bert_frozen": FROZEN / "models" / "bert_frozen",
    "tfidf": OUTPUT / "models" / "tfidf",
}
PROFILE_PATHS = {
    "bert": RECOMMENDATION / "profiles_bert.csv",
    "bert_frozen": FROZEN / "profiles_bert_frozen.csv",
    "tfidf": RECOMMENDATION / "profiles_tfidf.csv",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def listing_url(value):
    url = urlsplit(value)
    if url.scheme == "https" and url.hostname in {"www.airbnb.com", "www.airbnb.com.tw", "airbnb.com", "airbnb.com.tw"}:
        return value
    return None


def load_catalog():
    listings = {
        row["listing_id"]: {
            "listing_id": row["listing_id"],
            "name": row["name"],
            "url": listing_url(row["listing_url"]),
            "district": row["neighbourhood_cleansed"],
            "room_type": row["room_type"],
            "accommodates": int(row["accommodates"]),
            "rating": float(row["rating"]),
        }
        for row in read_csv(RECOMMENDATION / "selected_listings.csv")
    }
    profiles = {}
    for model, path in PROFILE_PATHS.items():
        if not path.is_file():
            continue
        records = {}
        for row in read_csv(path):
            listing_id = row["listing_id"]
            if listing_id not in listings or listing_id in records:
                raise ValueError(f"Invalid or duplicate listing ID in {path.name}: {listing_id}")
            aspects = {
                aspect: {
                    "score": float(row[SCORE_COLS[aspect]]),
                    "opinion_count": int(row[SCORE_COLS[aspect].replace("_score", "_opinion_count")]),
                }
                for aspect in ASPECTS
            }
            if any(not math.isfinite(item["score"]) or not 0 <= item["score"] <= 1 or item["opinion_count"] < 0
                   for item in aspects.values()):
                raise ValueError(f"Invalid aspect profile in {path.name}: {listing_id}")
            records[listing_id] = {
                **listings[listing_id],
                "review_count": int(row["review_count"]),
                "aspects": aspects,
            }
        if set(records) != set(listings):
            raise ValueError(f"Incomplete listing coverage in {path.name}")
        profiles[model] = records
    return profiles


def recommend(records, weights, limit):
    scored = sorted(
        (
            (weighted_profile_score({a: record["aspects"][a]["score"] for a in ASPECTS}, weights), listing_id)
            for listing_id, record in records.items()
        ),
        key=lambda item: (-item[0], item[1]),
    )
    return [
        {**records[listing_id], "rank": rank, "score": score}
        for rank, (score, listing_id) in enumerate(scored[:limit], 1)
    ]


def experiment_results():
    paths = {
        "tfidf": OUTPUT / "metrics_tfidf.json",
        "bert_frozen": FROZEN / "metrics_bert_frozen.json",
        "bert": OUTPUT / "metrics_bert.json",
    }
    classification = {name: read_json(path) for name, path in paths.items() if path.is_file()}
    ndcg = {}
    comparisons = {}
    for directory in (DRIVE_RUN, FROZEN):
        summary = directory / "ndcg_summary.csv"
        if summary.is_file():
            for row in read_csv(summary):
                ndcg[row["method"], row["k"]] = {
                    "method": row["method"], "k": int(row["k"]), "mean": float(row["mean_ndcg"]),
                    "std": float(row["std_ndcg"]), "cases": int(row["n_cases"]),
                }
        pairwise = directory / "ndcg_pairwise_comparison.csv"
        if pairwise.is_file():
            for row in read_csv(pairwise):
                comparisons[row["method_a"], row["method_b"], row["k"]] = {
                    "method_a": row["method_a"], "method_b": row["method_b"], "k": int(row["k"]),
                    "difference": float(row["mean_difference_a_minus_b"]),
                    "ci_low": float(row["bootstrap_95ci_low"]), "ci_high": float(row["bootstrap_95ci_high"]),
                    "p_value": float(row["wilcoxon_p_exploratory"]) if row["wilcoxon_p_exploratory"] else None,
                }
    statistics = OUTPUT / "statistics"
    experiment_one = statistics / "experiment_1"
    experiment_two = statistics / "experiment_2"
    review_sources = {
        "ranking": experiment_one / "summary.csv",
        "paired": experiment_one / "paired_tests.csv",
        "friedman": experiment_one / "friedman_three_models.csv",
        "stars": experiment_two / "ols_hc3.csv",
        "ablation": experiment_two / "ablation_summary.csv",
    }
    review = None
    if all(path.is_file() for path in review_sources.values()):
        review = {}
        for name, path in review_sources.items():
            review[name] = [
                {key: value if key in {"aspect", "model", "method", "a", "b", "family"} else float(value)
                 for key, value in row.items()}
                for row in read_csv(path)
            ]
        review["ols"] = read_json(experiment_two / "ols_summary.json")
    return {
        "classification": classification,
        "ndcg": list(ndcg.values()),
        "comparisons": list(comparisons.values()),
        "dataset": read_json(RECOMMENDATION / "dataset_manifest.json"),
        "review": review,
    }
