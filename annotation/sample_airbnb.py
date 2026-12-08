"""Prepare English Airbnb sentence candidates for annotation.

Run from your ABSA project root:
  python -m annotation.sample_airbnb --input ./data/reviews.csv --output-dir ./output/annotation
No extra Python packages required. English detection is heuristic; REVIEW the output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ASPECTS = ["Cleanliness", "Location", "Quietness", "Service", "Facilities", "Value", "Wi-Fi"]
STOPWORDS = set("the and was were is are it this that with for from very really but we you they our their had have has at to in of on a an my your so would could there as near not quite just also get did got place stay room apartment here nice great".split())
HINTS = {
    "Cleanliness": re.compile(r"\b(clean|dirty|spotless|hygien|filthy|stain|dusty|mold|mould|smell|tidy)\w*\b", re.I),
    "Location": re.compile(r"\b(location|located|subway|mrt|metro|station|transit|transport|nearby|neighborhood|neighbourhood|central|walkable|far from)\b", re.I),
    "Quietness": re.compile(r"\b(quiet|noisy|noise|loud|silence|silent|soundproof|traffic|street noise|sleep)\b", re.I),
    "Service": re.compile(r"\b(host|staff|owner|check.?in|check.?out|responsive|helpful|support|communication|reception|friendly)\b", re.I),
    "Facilities": re.compile(r"\b(bed|bathroom|shower|kitchen|air.?con|air.?condition|elevator|lift|heater|furniture|facilit|amenit|mattress|hot water|washing machine)\b", re.I),
    "Value": re.compile(r"\b(price|priced|expensive|cheap|worth|value|cost|overpriced|affordable|reasonable price|money)\b", re.I),
    "Wi-Fi": re.compile(r"\b(wi.?fi|internet|wireless|network|connection speed)\b", re.I),
}


def clean_text(s: str) -> str:
    s = html.unescape(s)
    s = re.sub(r"<\s*br\s*/?\s*>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]*>", " ", s)
    s = re.sub(r"https?://\S+|www\.\S+", "[URL]", s)
    s = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", s)
    return " ".join(s.split())


def split_sentences(s: str) -> list[str]:
    # Intentionally matches the regex in the supplied absa_common.split_sentences.
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", s) if x.strip()]


def likely_english(s: str) -> bool:
    # Fast heuristic, not a multilingual language detector; humans should check.
    if not (40 <= len(s) <= 350) or not (7 <= len(s.split()) <= 65):
        return False
    letters = [c for c in s if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters)/len(letters) < 0.97:
        return False
    tokens = re.findall(r"[A-Za-z]+", s.lower())
    if len(tokens) < 7:
        return False
    return sum(t in STOPWORDS for t in tokens) >= 3


def reservoir_add(pool: list[dict], row: dict, limit: int, seen: int, rng: random.Random):
    if len(pool) < limit:
        pool.append(row)
    else:
        j = rng.randrange(seen)
        if j < limit:
            pool[j] = row


def select_sample(random_pool, challenge_pool, n_random, n_challenge, seed):
    rng = random.Random(seed + 17)
    used_reviews, used_sentences, listing_counts = set(), set(), Counter()
    output = []

    def add(row, group):
        lid, rid, text = row["listing_id"], row["review_id"], row["text"]
        textkey = text.casefold()
        if rid in used_reviews or textkey in used_sentences or listing_counts[lid] >= 2:
            return False
        used_reviews.add(rid)
        used_sentences.add(textkey)
        listing_counts[lid] += 1
        output.append({**row, "set_type": group, "sentence_id": "s" + hashlib.sha1((rid + "|" + text).encode("utf-8")).hexdigest()[:12]})
        return True

    pool = random_pool.copy()
    rng.shuffle(pool)
    for row in pool:
        if sum(r["set_type"] == "random" for r in output) >= n_random:
            break
        add(row, "random")

    cats = list(ASPECTS)
    pools = {}
    for cat in cats:
        pool = challenge_pool[cat].copy()
        rng.shuffle(pool)
        pools[cat] = pool
    aim = Counter()
    while sum(aim.values()) < n_challenge:
        progress = False
        for cat in cats:
            if sum(aim.values()) >= n_challenge:
                break
            pool = pools[cat]
            while pool:
                row = pool.pop()
                if add(row, "challenge"):
                    aim[cat] += 1
                    progress = True
                    break
            # If no valid rows for this category, proceed to next.
        if not progress:
            break
    rng.shuffle(output)
    return output, dict(aim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="./data/reviews.csv")
    ap.add_argument("--output-dir", default="./output/annotation")
    ap.add_argument("--random", type=int, default=150)
    ap.add_argument("--challenge", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    src, dst = Path(args.input), Path(args.output_dir)
    if args.random < 1 or args.challenge < 0:
        ap.error("--random must be positive; --challenge must be nonnegative")
    dst.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    random_pool, challenge_pool = [], {a: [] for a in ASPECTS}
    random_seen, challenge_seen = 0, Counter()
    raw_reviews, eligible_reviews = 0, 0
    with src.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        required = {"listing_id", "id", "date", "comments"}
        if not required.issubset(rd.fieldnames or []):
            raise ValueError(f"Missing required CSV columns: {required-set(rd.fieldnames or [])}")
        for rec in rd:
            raw_reviews += 1
            text = clean_text(rec.get("comments") or "")
            if not text:
                continue
            sentences = [s for s in split_sentences(text) if likely_english(s)]
            if not sentences:
                continue
            eligible_reviews += 1
            # Only one sentence per original review to avoid overrepresenting it.
            sentence = rng.choice(sentences)
            row = {"listing_id": rec["listing_id"], "review_id": rec["id"], "date": rec["date"], "text": sentence}
            random_seen += 1
            reservoir_add(random_pool, row, 12000, random_seen, rng)
            for cat, pattern in HINTS.items():
                if pattern.search(sentence):
                    challenge_seen[cat] += 1
                    reservoir_add(challenge_pool[cat], row, 1800, challenge_seen[cat], rng)
    rows, strat_counts = select_sample(random_pool, challenge_pool, args.random, args.challenge, args.seed)
    fields = ["set_type", "sentence_id", "listing_id", "review_id", "date", "text", *ASPECTS, "review_status", "reviewer", "notes"]
    target = dst / "airbnb_annotation_template.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({**row, **{a: "" for a in ASPECTS}, "review_status": "", "reviewer": "", "notes": ""})
    print(f"Original reviews: {raw_reviews:,}; English-like eligible reviews: {eligible_reviews:,}")
    print(f"Candidates: {len(rows)}, random={sum(r['set_type']=='random' for r in rows)}, challenge={sum(r['set_type']=='challenge' for r in rows)}")
    print("Challenge keyword seed distribution (NOT true gold labels):", strat_counts)
    print("Output:", target)
    print("IMPORTANT: language heuristic and keyword targeting are imperfect. Manually check rows and keep the sets separate.")


if __name__ == "__main__":
    main()
