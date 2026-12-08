"""Merge LLM-generated 7-aspect labels into the editable annotation CSV.

Example:
 python -m annotation.merge_llm_labels --template ./output/annotation/airbnb_annotation_template.csv \
   --labels ./output/annotation/llm_labels.json --out ./output/annotation/airbnb_for_review.csv

All rows are left UNVERIFIED for mandatory human review.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

ASPECTS = ["Cleanliness", "Location", "Quietness", "Service", "Facilities", "Value", "Wi-Fi"]
LABELS = {"Positive", "Negative", "Neutral", "Not Mentioned"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--template", default="./samples/airbnb_annotation_template.csv")
    p.add_argument("--labels", nargs="*", default=[], help="One or more LLM JSON output files")
    p.add_argument("--labels-dir", default=None, help="Directory containing batch*.json LLM results")
    p.add_argument("--out", default="./output/annotation/airbnb_for_review.csv")
    a = p.parse_args()
    files = [Path(x) for x in a.labels]
    if a.labels_dir:
        files.extend(sorted(Path(a.labels_dir).glob("*.json")))
    if not files:
        p.error("Provide --labels FILE [FILE ...] or --labels-dir DIR")
    labels = []
    for source in files:
        with source.open(encoding="utf-8-sig") as f:
            batch = json.load(f)
        if isinstance(batch, dict) and "items" in batch:
            batch = batch["items"]
        if not isinstance(batch, list):
            raise ValueError(f"{source}: expected JSON list or {{'items': [...]}}")
        labels.extend(batch)
    byid = {}
    for item in labels:
        sid = str(item["sentence_id"])
        if sid in byid:
            raise ValueError(f"Duplicate LLM sentence_id: {sid}")
        mapping = item.get("labels", {})
        if set(mapping) != set(ASPECTS):
            raise ValueError(f"{sid}: must contain exactly 7 aspect labels; got {list(mapping)}")
        if any(v not in LABELS for v in mapping.values()):
            raise ValueError(f"{sid}: invalid label: {mapping}")
        byid[sid] = item
    with Path(a.template).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames
        rows = list(reader)
    matched = set()
    for row in rows:
        sid = row["sentence_id"]
        if sid not in byid:
            continue
        matched.add(sid)
        item = byid[sid]
        for aspect in ASPECTS:
            row[aspect] = item["labels"][aspect]
        row["review_status"] = "pending_review"
        if item.get("needs_review"):
            row["notes"] = (row.get("notes", "") + " [LLM FLAG] " + str(item.get("reason", ""))).strip()
    unknown = set(byid) - matched
    if unknown:
        raise ValueError(f"LLM outputs not found in template: {sorted(unknown)[:5]}")
    target = Path(a.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Merged {len(matched)}/{len(rows)} predictions into {target} (none marked verified).")

if __name__ == "__main__":
    main()
