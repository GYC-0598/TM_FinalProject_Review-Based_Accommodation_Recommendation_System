"""Infer ABSA per sentence/review and aggregate results by listing_id.

Examples:
python -m absa.predict_absa --backend tfidf --input ./output/examples/demo_input.json
python -m absa.predict_absa --backend bert --input ./output/examples/demo_input.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from absa.absa_common import ASPECTS, LABELS, json_dump, split_sentences


def load_predictor(backend, model_dir, batch_size, max_length):
    if backend == "tfidf":
        import joblib
        model = joblib.load(model_dir / "model.joblib")  # load only your trusted local model
        def predict(pairs):
            X = ["Aspect: " + a + " [SEP] Review: " + t for t,a in pairs]
            probs = model.predict_proba(X)
            columns = list(model.classes_)
            return [{label: float(row[columns.index(label)]) if label in columns else 0.0
                     for label in LABELS} for row in probs]
        return predict
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    def predict(pairs):
        results = []
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                sub = pairs[start:start+batch_size]
                texts = [t for t,a in sub]
                aspects = [a for t,a in sub]
                toks = tokenizer(texts, aspects, padding=True, truncation=True,
                                 max_length=max_length, return_tensors="pt")
                vals = model(**{k:v.to(device) for k,v in toks.items()}).logits.softmax(-1).cpu().numpy()
                for p in vals:
                    results.append({label: float(p[model.config.label2id[label]]) for label in LABELS})
        return results
    return predict


def build_profiles(processed):
    profiles = {}
    for r in processed:
        lid = r.get("listing_id")
        if lid is None or str(lid).strip() == "":
            continue
        lid = str(lid)
        if lid not in profiles:
            profiles[lid] = {"listing_id": lid, "review_count": 0,
                             "aspects": {a: Counter() for a in ASPECTS}}
        profiles[lid]["review_count"] += 1
        for segment in r["sentences"]:
            for aspect, pred in segment["aspects"].items():
                profiles[lid]["aspects"][aspect][pred["label"]] += 1
    result = []
    for lid in sorted(profiles):
        profile = profiles[lid]
        out = {"listing_id": lid, "review_count": profile["review_count"], "aspects": {}}
        for a,cnt in profile["aspects"].items():
            pos, neg = cnt["Positive"], cnt["Negative"]
            n = pos+neg
            out["aspects"][a] = {
                "positive": pos, "negative": neg,
                "neutral": cnt["Neutral"], "not_mentioned": cnt["Not Mentioned"],
                "opinion_count": n,
                "smoothed_positive_rate": round((pos+1)/(n+2), 4) if n else None,
            }
        result.append(out)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["bert", "bert_frozen", "tfidf"], default="bert")
    parser.add_argument("--input", default="./output/examples/demo_input.json")
    parser.add_argument("--output", default="./output/predictions.json")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--no-sentence-split", action="store_true")
    args = parser.parse_args()
    model_dir = Path(args.model_dir or f"./output/models/{args.backend}")
    if not model_dir.is_dir():
        parser.error(f"No trained model at {model_dir}; run python -m absa.train_absa first")
    with Path(args.input).open("r", encoding="utf-8") as f:
        request = json.load(f)
    if isinstance(request, list):
        request = {"reviews": request}
    if not isinstance(request, dict) or not isinstance(request.get("reviews"), list):
        parser.error("Input must be {'reviews': [...]} or a JSON array")
    requested_aspects = request.get("aspects", ASPECTS)
    if not isinstance(requested_aspects, list) or not requested_aspects:
        parser.error("aspects must be a nonempty list")
    bad = [a for a in requested_aspects if a not in ASPECTS]
    if bad or len(set(requested_aspects)) != len(requested_aspects):
        parser.error(f"Unknown or repeated aspects: {bad}; allowed: {ASPECTS}")
    reviews, segments, pairs = [], [], []
    for i, row in enumerate(request["reviews"]):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
            parser.error(f"reviews[{i}].text must be a nonempty string")
        review_id = str(row.get("review_id", f"review_{i+1}"))
        listing_id = row.get("listing_id")
        chunks = [row["text"].strip()] if args.no_sentence_split else split_sentences(row["text"])
        reviews.append({"review_id": review_id, "listing_id": listing_id,
                        "text": row["text"], "sentences": []})
        for chunk in chunks:
            seg = {"review_index": i, "text": chunk, "aspects": {}}
            segments.append(seg)
            pairs.extend((chunk,a) for a in requested_aspects)
    predictor = load_predictor(args.backend, model_dir, args.batch_size, args.max_length)
    probs = predictor(pairs)
    assert len(probs) == len(segments) * len(requested_aspects)
    for idx, seg in enumerate(segments):
        for j, aspect in enumerate(requested_aspects):
            p = probs[idx*len(requested_aspects)+j]
            label = max(LABELS, key=lambda x: p[x])
            seg["aspects"][aspect] = {"label": label,
                                      "confidence": round(p[label], 4),
                                      "probabilities": {k: round(p[k], 4) for k in LABELS}}
        del seg["review_index"]  # note where to append before deleting
    # Segment belonging determined in order; walk through review lengths to attach.
    offset = 0
    for r in reviews:
        chunks = [r["text"].strip()] if args.no_sentence_split else split_sentences(r["text"])
        n = len(chunks)
        r["sentences"] = segments[offset:offset+n]
        offset += n
        r["aspects"] = {}
        for aspect in requested_aspects:
            c = Counter(seg["aspects"][aspect]["label"] for seg in r["sentences"])
            pos, neg = c["Positive"], c["Negative"]
            if pos and neg:
                label = "Mixed"
            elif pos:
                label = "Positive"
            elif neg:
                label = "Negative"
            elif c["Neutral"]:
                label = "Neutral"
            else:
                label = "Not Mentioned"
            r["aspects"][aspect] = {"label": label, "sentence_counts": dict(c),
                                     "smoothed_positive_rate": round((pos+1)/(pos+neg+2), 4)
                                     if pos+neg else None}
    profiles = build_profiles(reviews)
    # Restricted aspects requested: profile export should include those aspects only.
    for profile in profiles:
        profile["aspects"] = {a: profile["aspects"][a] for a in requested_aspects}
    result = {"model": {"backend": args.backend, "model_dir": str(model_dir)},
              "aspects": requested_aspects, "class_labels": LABELS,
              "notes": ["Confidence is a model score, not necessarily calibrated.",
                        "Not Mentioned training labels are derived from absent annotations.",
                        "Smoothed positive rate=(positive+1)/(positive+negative+2); null means no opinions.",
                        "This is ABSA inference, NOT an evaluated recommendation ranking."],
              "reviews": reviews, "listing_profiles": profiles}
    json_dump(result, Path(args.output))
    print(f"Wrote {len(reviews)} review predictions and {len(profiles)} listing profiles to {args.output}")

if __name__ == "__main__":
    main()
