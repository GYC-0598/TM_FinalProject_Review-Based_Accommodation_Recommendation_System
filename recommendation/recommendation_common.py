"""Shared definitions for offline accommodation recommendation and NDCG experiments."""
from __future__ import annotations
import csv
import json
import math
import re
from pathlib import Path

ASPECTS = ("Cleanliness", "Location", "Quietness", "Service", "Facilities", "Value", "Wi-Fi")
LABELS = ("Not Mentioned", "Negative", "Neutral", "Positive")
WEIGHT_COLS = {a: "weight_" + a.lower().replace("-", "_") for a in ASPECTS}
SCORE_COLS = {a: a.lower().replace("-", "_") + "_score" for a in ASPECTS}


def weighted_profile_score(scores, weights):
    """Score a profile using scalars or aligned pandas Series by aspect."""
    total_weight = sum(weights[aspect] for aspect in ASPECTS)
    return sum(weights[aspect] * scores[aspect] for aspect in ASPECTS) / total_weight
DEFAULT_DIR = Path("output/recommendation")
PREFERRED_N = 4.0  # Pseudocount for prior; 2 positive and 2 negative opinions.


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def fix_surrogates(s):
    """Repair valid UTF-16 surrogate pairs while replacing isolated surrogates."""
    if not isinstance(s, str):
        return ""
    return s.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def clean_review(s):
    import html
    s = fix_surrogates(s)
    s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    return " ".join(s.split()).strip()


def english_heuristic(text):
    """Conservative deterministic English filter; NOT a validated language detector."""
    words = re.findall(r"[A-Za-z]+", text)
    if len(words) < 8 or len(text) < 45:
        return False
    ascii_ratio = sum(ord(c) < 128 for c in text) / max(len(text), 1)
    if ascii_ratio < .88:
        return False
    markers = set("the and that with this was were for very but our room place location apartment host stay had have from they you are we it is in to of a an i my on at as nice great good clean not near all there really would again here so us easy stayed everything amazing just close comfortable convenient walk minutes train night station bathroom bed friendly nice house communication thanks".split())
    return len(set(w.lower() for w in words) & markers) >= 2


def smoothed_positive_rate(positive, negative, prior=PREFERRED_N):
    """Beta(2,2) posterior mean at prior=4; no evidence -> 0.5, not a known quality score."""
    if positive < 0 or negative < 0:
        raise ValueError("Counts cannot be negative")
    return (positive + prior / 2.0) / (positive + negative + prior)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def dcg(relevances):
    return sum((2**float(rel) - 1.0) / math.log2(i + 2) for i, rel in enumerate(relevances))


def ndcg_at_k(relevances, all_relevance, k):
    """Assumes complete judgments for the SAME candidate pool."""
    if len(relevances) != len(all_relevance):
        raise ValueError("Ranking must cover the complete judged candidate pool")
    top = sorted(all_relevance, reverse=True)[:k]
    ideal = dcg(top)
    return dcg(relevances[:k]) / ideal if ideal > 0 else 0.0
