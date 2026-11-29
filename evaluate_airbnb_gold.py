"""Score TF-IDF/BERT against the same human-verified Airbnb Gold Test CSV.

Copy this file next to absa_common.py and predict_absa.py in your project.
Then run, e.g.:
  python evaluate_airbnb_gold.py --backend tfidf --gold ./output/annotation/airbnb_gold.csv
  python evaluate_airbnb_gold.py --backend bert --gold ./output/annotation/airbnb_gold.csv

The script DOES NOT train or modify your models.
"""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path

from absa_common import ASPECTS, LABELS, evaluate_by_aspect, evaluate_predictions, json_dump
from predict_absa import load_predictor


def load_gold(filename):
    rows, unverified, excluded = [], 0, 0
    seen = set()
    with Path(filename).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        needed = {"set_type", "sentence_id", "listing_id", "review_id", "text", "review_status", *ASPECTS}
        missing = needed - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            status = (row["review_status"] or "").strip().lower()
            if status == "exclude":
                excluded += 1
                continue
            if status != "verified":
                unverified += 1
                continue
            sid = row["sentence_id"].strip()
            if sid in seen:
                raise ValueError(f"Duplicate sentence_id {sid} at CSV line {line_number}")
            seen.add(sid)
            if row["set_type"] not in {"random", "challenge"}:
                raise ValueError(f"Invalid set_type at line {line_number}: {row['set_type']!r}")
            if not row["text"].strip():
                raise ValueError(f"Empty text at line {line_number}")
            for a in ASPECTS:
                if row[a] not in LABELS:
                    raise ValueError(f"Invalid gold label for {a} at line {line_number}: {row[a]!r}")
            rows.append(row)
    if not rows:
        raise ValueError("No verified rows. After human review, set review_status to 'verified'.")
    print(f"Verified sentences: {len(rows)}, skipped pending: {unverified}, excluded: {excluded}")
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["tfidf","bert"], required=True)
    ap.add_argument("--gold", default="./output/annotation/airbnb_gold.csv")
    ap.add_argument("--output-dir", default="./output")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=192)
    args=ap.parse_args()
    reviews=load_gold(args.gold)
    pairs, samples=[], []
    for row in reviews:
        for aspect in ASPECTS:
            pairs.append((row["text"], aspect))
            samples.append({"sentence_id":row["sentence_id"],"review_id":row["review_id"],
                            "listing_id":row["listing_id"],"set_type":row["set_type"],
                            "text":row["text"],"aspect":aspect,"label":row[aspect]})
    md = Path(args.model_dir or f"./output/models/{args.backend}")
    if not md.exists():
        raise FileNotFoundError(f"Model not found: {md}")
    pred = load_predictor(args.backend, md, args.batch_size, args.max_length)
    probs = pred(pairs)
    if len(probs)!=len(samples):
        raise RuntimeError("Model returned an unexpected number of predictions")
    guesses=[max(LABELS, key=lambda l: p[l]) for p in probs]
    def report(ids):
        subset=[samples[i] for i in ids]
        truth=[s["label"] for s in subset]
        guessed=[guesses[i] for i in ids]
        result=evaluate_predictions(truth,guessed)
        result["by_aspect"]=evaluate_by_aspect(subset, guessed)
        result["n_sentences"]=len({s["sentence_id"] for s in subset})
        return result
    outcome={"dataset":"Airbnb human-verified annotations", "backend":args.backend,
             "note":"Random and keyword-challenge sets MUST be reported separately. 'Not Mentioned' is not a true sentiment.",
             "all_verified_descriptive_only":report(list(range(len(samples))))}
    for group in ("random","challenge"):
        ix=[i for i,s in enumerate(samples) if s["set_type"] == group]
        if ix:
            outcome[group]=report(ix)
    outdir=Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    name=f"airbnb_{args.backend}"
    json_dump(outcome, outdir / f"metrics_{name}.json")
    rows=[]
    for s, predlab, pr in zip(samples, guesses, probs):
        rows.append({**s, "prediction":predlab, "correct":int(s["label"]==predlab),
                     "confidence":round(float(pr[predlab]),5)})
    with (outdir/f"predictions_{name}.csv").open("w", encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for group in ("random","challenge"):
        if group in outcome:
            m=outcome[group]
            print(f"{group}: sentences={m['n_sentences']}, pairs={m['n_pairs']}, "
                  f"macroF1={m['macro_f1_four_way']:.4f}, mentionF1={m['mentioned_detection']['f1']:.4f}")
    print("Output:", outdir/f"metrics_{name}.json")

if __name__ == "__main__":
    main()
