"""Compare saved model rankings under human and rule-based aspect relevance."""

from collections import Counter
from math import comb
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd

from recommendation.recommendation_common import ASPECTS, WEIGHT_COLS, write_json


SOURCE = Path("output/recommendation")
OUTPUT = Path("output/reproduction/aspect_labels")
METHODS = ("tfidf", "bert_frozen", "bert")
KEYS = ["case_id", "listing_id"]
ASPECT_RULES = {
    "Cleanliness": (
        r"clean(?:liness)?|dirty|spotless|filthy|dusty|mold|mould|stains?|cockroaches?|bugs?",
        r"(?<!not )\bclean\b|spotless|immaculate|well[- ]maintained|very tidy",
        r"not (?:very |that |so )?clean|dirty|filthy|dusty|mol[du]d|mold|mould|stains?|cockroaches?|bugs?",
    ),
    "Location": (
        r"location|mrt|metro|subway|station|transport|bus stop|neighbou?rhood|area|convenien\w+|walk(?:ing)? distance|nearby",
        r"convenient|central|close to|near |nearby|walking distance|short walk|easy access|great|excellent|good|ideal|perfect|accessible",
        r"inconvenient|far from|long walk|hard to find|difficult to (?:find|reach)|poor location|not (?:near|close|convenient)",
    ),
    "Quietness": (
        r"quiet|peaceful|noise|noisy|loud|soundproof\w*|thin walls|hear\b",
        r"quiet|peaceful|no noise|not noisy|good soundproofing",
        r"noisy|noise|loud|thin walls|not quiet|could hear|poor soundproofing",
    ),
    "Service": (
        r"host(?:s|ess)?|staff|owner|communication|respond\w*|check[- ]?in|check[- ]?out",
        r"helpful|friendly|responsive|quick|kind|welcoming|accommodating|easy|smooth|great|amazing|fantastic|nice|excellent",
        r"unhelpful|unresponsive|rude|slow|difficult|confusing|ignored|no response|late|poor|bad|complicated",
    ),
    "Facilities": (
        r"room|bed|mattress|shower|bathroom|kitchen|elevator|lift|stairs|air condition\w*|aircon|amenities|facilities|washer|washing machine|laundry|water",
        r"comfortable|spacious|well[- ]equipped|works? well|good|great|excellent|nice|modern|plenty|strong water pressure",
        r"uncomfortable|cramped|broken|did not work|didn['’]t work|not working|no (?:lift|elevator|hot water|air conditioning)|small|weak water pressure",
    ),
    "Value": (
        r"value|price|cost|rates?|expensive|cheap|affordable|money|overpriced|worth",
        r"affordable|reasonable|worth (?:it|the)|great value|good value|fair price|cheap",
        r"overpriced|expensive|not worth|poor value|too much|pricey",
    ),
    "Wi-Fi": (
        r"wi[- ]?fi|internet",
        r"fast|strong|stable|reliable|worked well|works well|good|great",
        r"slow|weak|unstable|unreliable|spotty|no wi[- ]?fi|no internet|did(?: not|n['’]t) work|not working|poor|bad",
    ),
}


def compile_rule(pattern):
    return re.compile(r"\b(?:" + pattern + r")\b", re.IGNORECASE)


RULES = {name: tuple(map(compile_rule, rules)) for name, rules in ASPECT_RULES.items()}
CLAUSES = re.compile(r"(?<=[.!?;])\s+|\s*[;,]\s*|\s+(?:but|however|although|except)\s+", re.I)


def annotate(text):
    """Return scores plus the first clause for each kind of matched evidence."""
    clauses = CLAUSES.split(text)
    record = {}
    for aspect, (topic, positive, negative) in RULES.items():
        evidence = {}
        for clause in clauses:
            if not topic.search(clause):
                continue
            # Suppress terms inside explicit positive noise / negative-phrase matches.
            if aspect == "Quietness":
                negative_text = re.sub(r"\b(?:no noise|not noisy)\b", "", clause, flags=re.I)
            else:
                negative_text = clause
            positive_text = negative.sub("", clause)
            if aspect == "Quietness" and re.search(r"\b(?:no noise|not noisy)\b", clause, re.I):
                positive_text = clause
            if positive.search(positive_text):
                evidence.setdefault("positive", clause.strip())
            if negative.search(negative_text):
                evidence.setdefault("negative", clause.strip())
            evidence.setdefault("mention", clause.strip())
        if "mention" in evidence:
            score = 2 + int("positive" in evidence) - int("negative" in evidence)
            record[aspect] = score
            record[f"{aspect}_evidence"] = " | ".join(dict.fromkeys(
                evidence.get(kind) for kind in ("positive", "negative", "mention") if kind in evidence
            ))
        else:
            record[aspect] = None
            record[f"{aspect}_evidence"] = None
    return record


def read(path):
    return pd.read_csv(path, dtype={key: "string" for key in (*KEYS, "review_id")}, encoding="utf-8-sig")


def save(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def run_evaluation(directory, labels, rankings, candidates, source):
    directory.mkdir(parents=True, exist_ok=True)
    save(labels, directory / "relevance_labels.csv")
    save(rankings, directory / "recommendation_rankings.csv")
    save(candidates, directory / "evaluation_candidates.csv")
    subprocess.run([
        sys.executable, "-m", "evaluation.evaluate_ndcg", "--output-dir", str(directory),
        "--label-source", source,
    ], check=True)
    return read(directory / "ndcg_summary.csv"), read(directory / "ndcg_pairwise_comparison.csv")


def tie_rate(labels):
    pairs = 0
    ties = 0
    for _, group in labels.groupby("case_id"):
        ties += sum(comb(n, 2) for n in Counter(group.relevance.round(9)).values())
        pairs += comb(len(group), 2)
    return ties / pairs


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reviews = read(SOURCE / "selected_reviews.csv")
    if reviews.review_id.duplicated().any():
        raise ValueError("Duplicate review IDs")
    annotations = pd.concat([
        reviews[["listing_id", "review_id"]],
        pd.DataFrame([annotate(text) for text in reviews.text]),
    ], axis=1)
    save(annotations, OUTPUT / "review_aspect_labels.csv")
    groups = annotations.groupby("listing_id")[list(ASPECTS)]
    means, counts = groups.mean(), groups.count()
    profiles = means.join(counts.add_suffix("_review_count")).reset_index()
    save(profiles, OUTPUT / "listing_aspect_scores.csv")

    candidates = read(SOURCE / "evaluation_candidates.csv")
    preferences = read(SOURCE / "preference_cases.csv")
    annotated = candidates.merge(profiles, on="listing_id", validate="many_to_one").merge(
        preferences[["case_id", *WEIGHT_COLS.values()]], on="case_id", validate="many_to_one"
    )
    scores = annotated[list(ASPECTS)]
    weights = annotated[list(WEIGHT_COLS.values())].set_axis(ASPECTS, axis=1)
    # Map the 1–3 aspect average to the same 0–3 bounds as human relevance.
    weighted = weights * scores.fillna(2)
    annotated["weighted_aspects_1_to_3"] = weighted.sum(axis=1) / weights.sum(axis=1)
    annotated["relevance"] = 1.5 * (annotated["weighted_aspects_1_to_3"] - 1)
    observed_weights = weights.where(scores.notna(), 0).sum(axis=1)
    sensitivity = annotated[KEYS].assign(relevance=1.5 * (
        ((weights * scores).sum(axis=1) / observed_weights).fillna(2) - 1
    ))
    save(annotated, OUTPUT / "case_aspect_scores.csv")

    previous = Path("output/reproduction")
    human = read(previous / "drive_models" / "relevance_labels.csv")
    frozen = read(previous / "frozen_bert" / "recommendation_rankings.csv")
    ranking = read(SOURCE / "recommendation_rankings.csv")
    rankings = pd.concat([
        ranking[ranking.method.isin(("tfidf", "bert"))],
        frozen[frozen.method == "bert_frozen"],
    ], ignore_index=True)
    if set(rankings.method) != set(METHODS):
        raise ValueError("Missing an archived ranking method")
    variants = [
        ("human", human, "original independent human relevance"),
        ("aspect_midpoint", annotated[KEYS + ["relevance"]], "rule-based aspect labels; missing aspects use midpoint"),
        ("aspect_observed", sensitivity, "rule-based aspect labels; renormalize over observed aspects"),
    ]
    summaries = []
    gaps = []
    for name, labels, source in variants:
        summary, comparisons = run_evaluation(OUTPUT / name, labels, rankings, candidates, source)
        summaries.append(summary.assign(label_version=name, tie_rate=tie_rate(labels)))
        gaps.append(comparisons.assign(label_version=name))
    results = pd.concat(summaries, ignore_index=True)
    baseline = results[results.label_version == "human"].set_index(["method", "k"]).mean_ndcg
    results["change_vs_human"] = results.mean_ndcg - pd.MultiIndex.from_frame(
        results[["method", "k"]]
    ).map(baseline)
    save(results, OUTPUT / "comparison.csv")
    save(pd.concat(gaps, ignore_index=True), OUTPUT / "pairwise_comparison.csv")
    write_json(OUTPUT / "coverage.json", {
        "reviews": len(reviews), "listings": len(means), "candidate_pairs": len(candidates),
        "review_annotations_per_aspect": annotations[list(ASPECTS)].count().to_dict(),
        "listing_coverage_per_aspect": means.count().to_dict(),
        "missing_policy_primary": "impute 2 after pooling observed ratings",
        "missing_policy_sensitivity": "skip missing aspects and renormalize weights",
        "relevance_mapping": "1.5 * (weighted aspect score - 1)",
        "annotation": "deterministic phrase rules, unverified; 1 adverse, 2 mixed or mention only, 3 favorable",
    })


if __name__ == "__main__":
    main()
