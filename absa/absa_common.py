"""TRABL-specific parsing, mapping, sentence splitting and metrics.

All raw categories below have been checked against the uploaded TRABL hotels subset.
"""
from __future__ import annotations

import ast
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

ASPECT_CATEGORIES = {
    "Cleanliness": ["housekeeping clean", "room cleanliness"],
    "Location": ["central location", "public transport options nearby",
                 "connection to the airport", "food and drink options nearby",
                 "shopping area, shops nearby", "location safety, safe area"],
    "Quietness": ["area quietness", "room quietness"],
    "Service": ["property staff and service support", "reception", "check-in/check-out",
                "english speaking staff", "room service", "concierge service"],
    "Facilities": ["property facilities", "room amenities", "room comfort", "bed comfort",
                   "bed", "bathroom", "bathroom comfort", "shower comfort", "airconditioning",
                   "kitchen", "room temperature", "room window", "elevator", "heating", "laundry"],
    "Value": ["value for money", "extra charges", "food (by property) value for money"],
    "Wi-Fi": ["wifi connection"],
}
ASPECTS = list(ASPECT_CATEGORIES)
CATEGORY_TO_ASPECT = {
    cat.lower().strip(): name
    for name, cats in ASPECT_CATEGORIES.items() for cat in cats
}
LABELS = ["Not Mentioned", "Negative", "Neutral", "Positive"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


def find_split_file(data_dir: Path, split: str) -> Path:
    for ending in (".jsonl", ".json"):
        path = data_dir / (split + ending)
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find {split}.jsonl or {split}.json in {data_dir}")


def load_json_records(path: Path):
    """Handles JSONL as uploaded, or a proper JSON array in a .json file."""
    with path.open("r", encoding="utf-8-sig") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[":
            rows = json.load(f)
            if not isinstance(rows, list):
                raise ValueError(f"Expected a JSON array in {path}")
            yield from rows
        else:
            for no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"JSONL parse error in {path}:{no}: {exc}") from exc


def fix_surrogates(text: str) -> str:
    """Recombine UTF-16 surrogate pairs into real characters.

    TRABL's `label` is a Python-literal string where emoji are written as
    escaped surrogate pairs (e.g. '\\ud83d\\udc4d'). ast.literal_eval turns
    them into two lone surrogates instead of one emoji, and the HuggingFace
    fast tokenizer (Rust) rejects such strings with
    "TypeError: TextInputSequence must be str".
    """
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def parse_label(value):
    """TRABL stores list-of-dicts as a Python literal *string*, not true JSON."""
    if isinstance(value, list):
        result = value
    elif isinstance(value, str):
        try:
            result = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            result = json.loads(value)
    else:
        raise TypeError(f"Unexpected TRABL label type: {type(value)}")
    if not isinstance(result, list):
        raise ValueError("TRABL label must decode to a list")
    return result


def hotel_review_ids(path: Path, annotator: int = 1):
    return {
        str(row["id_source"])
        for row in load_json_records(path)
        if str(row.get("id_source", "")).startswith("hotels:")
        and int(row.get("annotator", -1)) == annotator
    }


def make_samples(path: Path, *, split: str, annotator: int = 1,
                 train_neg_per_snippet: int = 2, seed: int = 42):
    """Generate (snippet, aspect)->4-way label pairs from Hotel records.

    Annotator 1 is used by default: two annotators label the SAME review.
    Missing aspect categories become synthetic 'Not Mentioned' labels, assuming
    the original annotations are complete for those categories. This is weak
    supervision: true absence has not been independently verified.
    """
    grouped = defaultdict(lambda: defaultdict(set))
    source_ids = set()
    skipped_blank = 0
    raw_categories = Counter()
    for row in load_json_records(path):
        if not str(row.get("id_source", "")).startswith("hotels:"):
            continue
        if int(row.get("annotator", -1)) != annotator:
            continue
        source_id = str(row["id_source"])
        source_ids.add(source_id)
        for item in parse_label(row["label"]):
            raw_cat = str(item.get("aspect category", "")).strip().lower()
            raw_categories[raw_cat] += 1
            snippet = str(item.get("snippet", "")).strip() or str(row.get("text", "")).strip()
            snippet = fix_surrogates(" ".join(snippet.split()))
            if not snippet:
                skipped_blank += 1
                continue
            key = (source_id, snippet)
            # Create snippet group even if its labels have only out-of-scope categories.
            _ = grouped[key]
            aspect = CATEGORY_TO_ASPECT.get(raw_cat)
            sentiment = str(item.get("sentiment", "")).capitalize()
            if aspect and sentiment in LABEL2ID and sentiment != "Not Mentioned":
                grouped[key][aspect].add(sentiment)

    rng = random.Random(seed)
    samples = []
    conflicts = Counter()
    for (source_id, snippet), aspect_labels in sorted(grouped.items()):
        valid = {}
        for aspect, options in aspect_labels.items():
            if len(options) == 1:
                valid[aspect] = next(iter(options))
            elif len(options) > 1:
                # No single defensible label if same snippet/aspect has mixed views.
                conflicts[aspect] += 1
        for aspect, label in valid.items():
            samples.append({"source_id": source_id, "text": snippet,
                            "aspect": aspect, "label": label})
        # Never turn a conflicting aspect into a synthetic negative.
        negatives = [a for a in ASPECTS if a not in aspect_labels]
        if split == "train":
            rng.shuffle(negatives)
            negatives = negatives[:train_neg_per_snippet]
        for aspect in negatives:
            samples.append({"source_id": source_id, "text": snippet,
                            "aspect": aspect, "label": "Not Mentioned"})
    if not samples:
        raise ValueError(f"No hotel ABSA samples were made from {path}")
    summary = {
        "file": str(path), "annotator": annotator, "hotel_reviews": len(source_ids),
        "unique_snippets": len(grouped), "pairs": len(samples),
        "labels": dict(Counter(x["label"] for x in samples)),
        "aspects": dict(Counter(x["aspect"] for x in samples)),
        "conflicting_snippet_aspects_discarded": dict(conflicts),
        "blank_snippets_skipped": skipped_blank,
        "unmapped_source_categories_top_20": [
            {"category": cat, "count": count}
            for cat, count in raw_categories.most_common()
            if cat not in CATEGORY_TO_ASPECT
        ][:20],
        "train_negative_pairs_per_snippet": train_neg_per_snippet if split == "train" else "all",
        "synthetic_not_mentioned_warning": "Missing aspect=weak negative label, not independently annotated."
    }
    return samples, summary


def evaluate_predictions(gold, pred):
    all_labels = LABELS
    report = classification_report(gold, pred, labels=all_labels, zero_division=0, output_dict=True)
    true_mentioned = [g != "Not Mentioned" for g in gold]
    pred_mentioned = [p != "Not Mentioned" for p in pred]
    mention_p, mention_r, mention_f1, _ = precision_recall_fscore_support(
        true_mentioned, pred_mentioned, average="binary", zero_division=0
    )
    return {
        "n_pairs": len(gold),
        "accuracy": float(np.mean(np.array(gold) == np.array(pred))),
        "macro_f1_four_way": float(f1_score(gold, pred, labels=all_labels, average="macro", zero_division=0)),
        "macro_f1_sentiment_only_classes": float(f1_score(
            gold, pred, labels=["Negative", "Neutral", "Positive"], average="macro", zero_division=0
        )),
        "mentioned_detection": {"precision": float(mention_p), "recall": float(mention_r), "f1": float(mention_f1)},
        "classification_report": report,
        "confusion_matrix_labels": all_labels,
        "confusion_matrix": confusion_matrix(gold, pred, labels=all_labels).tolist(),
    }


def json_dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def split_sentences(text):
    """Lightweight rule segmentation. Replace with a proper sentence segmenter if needed."""
    text = fix_surrogates(" ".join(text.split()))
    if not text:
        return []
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text) if p.strip()]


def evaluate_by_aspect(samples, pred):
    """Per-aspect 4-way F1 and mention detection; useful for sparse Wi-Fi/Quietness."""
    result = {}
    for aspect in ASPECTS:
        selected = [(row["label"], guess) for row, guess in zip(samples, pred) if row["aspect"] == aspect]
        if not selected:
            continue
        actual, guessed = zip(*selected)
        result[aspect] = {
            "n_pairs": len(selected),
            "macro_f1_four_way": float(f1_score(actual, guessed, labels=LABELS,
                                                 average="macro", zero_division=0)),
            "support_by_label": dict(Counter(actual)),
            "predictions_by_label": dict(Counter(guessed)),
        }
    return result
