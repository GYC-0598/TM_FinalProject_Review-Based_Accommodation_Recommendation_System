"""Create matched Airbnb candidate listings/reviews and blinded human judgment packages.

Reads ./data/listings.csv.gz and ./data/reviews.csv by default.
Writes all files under ./output/recommendation by default.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from recommendation.recommendation_common import ASPECTS, WEIGHT_COLS, clean_review, english_heuristic, write_json

# Each case is a user preference query, NOT a model-generated rating.
# Five-level importance values, nonnegative: no constraint/importance is 0.
CASE_SPECS = [
 ("Quiet business trip", "Quiet and clean accommodation to work and rest; location is less important.", (5,1,5,1,2,1,4)),
 ("Metro access", "Easy public transport access and a clean room; noise matters less.", (4,5,1,1,1,2,1)),
 ("Remote work", "Reliable Wi-Fi, quiet rooms, and a comfortable workspace.", (3,2,5,1,4,2,5)),
 ("Budget traveler", "Good value and convenient transport, while keeping cleanliness acceptable.", (3,4,1,1,2,5,1)),
 ("Light sleeper", "Very quiet room with good cleanliness and service.", (4,1,5,4,2,1,1)),
 ("Comfort first", "A clean comfortable room with facilities and good service.", (5,1,2,4,5,1,2)),
 ("Host support", "Responsive helpful host and an easy stay with good amenities.", (3,2,1,5,4,1,2)),
 ("Affordable amenities", "Good value and strong facilities, with basic cleanliness.", (3,1,1,1,5,5,2)),
 ("Quiet city stay", "Quiet environment despite being close to city attractions and transport.", (3,5,5,1,2,1,1)),
 ("Internet priority", "Fast reliable Wi-Fi with practical facilities and convenient location.", (2,4,2,1,4,1,5)),
 ("Careful cleanliness", "Excellent cleanliness and a quiet environment; other factors are secondary.", (5,1,5,1,1,1,1)),
 ("Helpful stay", "Friendly service, a clean room, and good location.", (4,4,1,5,1,1,1)),
 ("Easy commute", "Easy access to metro or transport, strong value and useful facilities.", (2,5,1,1,4,4,1)),
 ("Long work visit", "Comfortable facilities, reliable Wi-Fi and a quiet room.", (3,2,5,2,5,2,5)),
 ("First-time visitor", "Safe convenient location and helpful hosts, with a clean room.", (4,5,1,5,2,1,1)),
 ("Affordable quiet room", "Quiet, clean accommodation offering good value.", (5,1,5,1,2,5,1)),
 ("Convenience and comfort", "Convenient location with comfortable facilities and cleanliness.", (5,5,1,1,5,1,1)),
 ("Reliable accommodation", "Clean stay and strong service, Wi-Fi and facilities.", (5,1,2,5,4,1,4)),
 ("Value near attractions", "Good value near restaurants and transit, with acceptable cleanliness.", (3,5,1,1,2,5,1)),
 ("Relaxed stay", "Quiet place, helpful service and clean comfortable facilities.", (5,1,5,4,4,1,1)),
]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listings", default="./data/listings.csv.gz")
    p.add_argument("--reviews", default="./data/reviews.csv")
    p.add_argument("--output-dir", default="./output/recommendation")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--n-listings", type=int, default=100)
    p.add_argument("--min-english-reviews", type=int, default=12)
    p.add_argument("--reviews-per-listing", type=int, default=12)
    p.add_argument("--candidate-per-case", type=int, default=10)
    p.add_argument("--exclude-annotation", default="", help="Optional Airbnb ABSA annotation CSV: exclude these review_ids from ranking inference")
    args=p.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    if args.n_listings < args.candidate_per_case or args.reviews_per_listing < 1:
        p.error("Need at least as many listings as candidates per case and >=1 review per listing")
    L=pd.read_csv(args.listings,compression="infer",dtype={"id":"string"},low_memory=False)
    if "id" not in L or "review_scores_rating" not in L:
        p.error("Listings needs id and review_scores_rating")
    L["listing_id"]=L.id.astype("string")
    L["rating"]=pd.to_numeric(L.review_scores_rating, errors="coerce")
    L["price_numeric"]=pd.to_numeric(L.price.astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce")
    # Deliberately do not automatically convert currencies: source price unit must be checked.
    R=pd.read_csv(args.reviews,compression="infer", dtype={"listing_id":"string","id":"string"},low_memory=False)
    needed={"listing_id","id","comments"}
    if not needed.issubset(R.columns): p.error(f"Reviews missing columns: {needed-set(R.columns)}")
    R=R.rename(columns={"id":"review_id"})
    R["text"]=R.comments.map(clean_review)
    R=R[R["text"].map(english_heuristic)].copy()
    R=R.drop_duplicates(subset=["listing_id","review_id"]).copy()
    if args.exclude_annotation:
        annotation=pd.read_csv(args.exclude_annotation, dtype={"review_id":"string"}, low_memory=False)
        if "review_id" not in annotation: p.error("Annotation file must include review_id")
        excluded=set(annotation.review_id.dropna().astype(str));R=R[~R.review_id.astype(str).isin(excluded)]
    R["date"]=pd.to_datetime(R.get("date"),errors="coerce")
    R=R.dropna(subset=["date"])
    # All candidate listings have >=min English comments, a rating and (when present) a price.
    counts=R.groupby("listing_id").size()
    L["eligible_english_reviews"]=L.listing_id.map(counts).fillna(0).astype(int)
    eligible=L[(L.eligible_english_reviews>=args.min_english_reviews)&L.rating.between(1,5)&L.price_numeric.notna()].copy()
    # Separate score bands to avoid selecting only 4.9+ houses (a frequent recommendation bias).
    eligible["rating_band"]=pd.cut(eligible.rating,bins=[0,4.5,4.8,5.0001],labels=["low","mid","high"],include_lowest=True)
    rng=np.random.default_rng(args.seed)
    quotas={"low":int(round(args.n_listings*.15)),"mid":int(round(args.n_listings*.35))}
    quotas["high"]=args.n_listings-quotas["low"]-quotas["mid"]
    parts=[];used=set()
    for band,n in quotas.items():
        group=eligible[eligible.rating_band==band]
        ids=rng.choice(group.index.to_numpy(),size=min(n,len(group)),replace=False) if len(group) else []
        parts.extend(list(ids));used.update(ids)
    extra=args.n_listings-len(parts)
    if extra>0:
        left=eligible.loc[~eligible.index.isin(used)].index.to_numpy()
        if len(left)<extra: p.error(f"Only {len(eligible)} eligible listings; lower n-listings or min-english-reviews")
        parts.extend(rng.choice(left,size=extra,replace=False).tolist())
    picked=eligible.loc[parts].copy()
    picked=picked.sort_values("listing_id",key=lambda s:s.astype(str)).reset_index(drop=True)
    # Deterministic per-listing review selection. Prefer recent reviews but avoid exclusively last month's posts.
    by_id={k:g.sort_values(["date","review_id"],ascending=[False,True]).copy() for k,g in R[R.listing_id.isin(picked.listing_id)].groupby("listing_id")}
    selected=[]
    for lid in picked.listing_id:
        group=by_id[lid]
        n=min(args.reviews_per_listing,len(group))
        recent_n=min(n, max(1, n//2))
        recent=group.iloc[:recent_n]
        other=group.iloc[recent_n:]
        remainder=n-recent_n
        if remainder>0:
            # Selection from the rest; newest half always included.
            old=other.sample(n=min(remainder,len(other)),random_state=int(rng.integers(1,2**31-1)))
            chosen=pd.concat([recent,old],ignore_index=True)
        else:chosen=recent
        selected.append(chosen.sort_values(["date","review_id"],ascending=[False,True]))
    S=pd.concat(selected,ignore_index=True)[["listing_id","review_id","date","text"]]
    S["date"]=S.date.dt.strftime("%Y-%m-%d")
    # Preserve full text for the classifier and for human evidence; don't use ratings to label preferences.
    Lkeep=["listing_id","name","listing_url","neighbourhood_cleansed","room_type","property_type",
           "accommodates","bedrooms","bathrooms","price_numeric","rating","number_of_reviews",
           "eligible_english_reviews","minimum_nights","rating_band","amenities"]
    picked[Lkeep].to_csv(out/"selected_listings.csv",index=False,encoding="utf-8-sig")
    S.to_csv(out/"selected_reviews.csv",index=False,encoding="utf-8-sig")
    # Input is dataset-neutral; each selected review is keyed to a listing_id.
    with (out/"model_input.jsonl").open("w",encoding="utf-8") as f:
        for x in S.itertuples(index=False):
            f.write(json.dumps({"listing_id":str(x.listing_id),"review_id":str(x.review_id),"text":x.text},ensure_ascii=False)+"\n")
    cases=[]
    for i,(title,desc,weights) in enumerate(CASE_SPECS,1):
        item={"case_id":f"case_{i:02d}","title":title,"preference_text":desc}
        item.update({WEIGHT_COLS[a]:int(w) for a,w in zip(ASPECTS,weights)})
        cases.append(item)
    C=pd.DataFrame(cases);C.to_csv(out/"preference_cases.csv",index=False,encoding="utf-8-sig")
    # Fixed BEFORE seeing model predictions, complete 10-listing candidate pools for each case.
    # Round-robin through shuffled listings twice; each query has an equal-sized candidate pool.
    pools=[]
    ids=rng.permutation(picked.listing_id.astype(str).to_numpy())
    for i,row in C.iterrows():
        # Rotation over candidate universe: balanced exposure. A different shuffle every full round.
        length=len(ids);start=(i*args.candidate_per_case)%length
        order=np.roll(ids,-start)
        # deterministic but not sorted by rating: random permutation, use index-specific RNG.
        batch=order[:args.candidate_per_case].copy()
        for lid in batch:
            pools.append({"case_id":row.case_id,"listing_id":str(lid)})
    P=pd.DataFrame(pools)
    # Shuffle per case to suppress inadvertent ordering clues from IDs.
    P=P.groupby("case_id",group_keys=False).sample(frac=1,random_state=args.seed+7).reset_index(drop=True)
    P.to_csv(out/"evaluation_candidates.csv",index=False,encoding="utf-8-sig")
    # Human blind packets: hide rating, model output and method-derived score, show same review text as model.
    listing_map={str(k): row for k,row in picked.set_index("listing_id").iterrows()}
    comment_map={str(k): g for k,g in S.groupby("listing_id")}
    case_map={r.case_id:r for r in C.itertuples(index=False)}
    evaluation=[]
    for p_row in P.itertuples(index=False):
        case=case_map[p_row.case_id];lid=str(p_row.listing_id)
        data=listing_map[lid]
        comments=comment_map[lid]
        # One cell contains all model-visible reviews, so annotators can inspect the same evidence.
        evidence="\n\n".join(f"[{k+1} | {rec.date}] {rec.text}" for k,rec in enumerate(comments.itertuples(index=False)))
        evaluation.append({"case_id":case.case_id,"preference_text":case.preference_text,"listing_id":lid,
                           "listing_name":data["name"],"district":data["neighbourhood_cleansed"],
                           "room_type":data["room_type"],"accommodates":data["accommodates"],
                           "price_as_listed":data["price_numeric"],"n_reviews":len(comments),
                           "review_evidence":evidence,"relevance":"","reviewer":"","notes":""})
    H=pd.DataFrame(evaluation)
    H.to_csv(out/"human_evaluation_all_blank.csv",index=False,encoding="utf-8-sig")
    # A: cases 01-12, B: 01,02,11-20. 4 cases are double-rated, all 20 are covered.
    # Both sheets intentionally overlap; do not concatenate them naively.
    ca={f"case_{i:02d}" for i in range(1,13)}
    cb={"case_01","case_02"}|{f"case_{i:02d}" for i in range(11,21)}
    H[H.case_id.isin(ca)].to_csv(out/"human_evaluation_A.csv",index=False,encoding="utf-8-sig")
    H[H.case_id.isin(cb)].to_csv(out/"human_evaluation_B.csv",index=False,encoding="utf-8-sig")
    stats={"source_listings":len(L),"source_reviews":len(pd.read_csv(args.reviews,usecols=["id"])),
           "english_reviews_after_filter_exclusion":len(R),"eligible_listing_count":len(eligible),
           "selected_listing_count":len(picked),"selected_review_count":len(S),
           "cases":len(C),"candidates_per_case":args.candidate_per_case,
           "human_pairs":len(H),"human_A_rows":len(H[H.case_id.isin(ca)]),"human_B_rows":len(H[H.case_id.isin(cb)]),
           "overlap_cases":sorted(ca&cb),"seed":args.seed,"rating_band_counts":picked.rating_band.value_counts().to_dict(),
           "district_counts":picked.neighbourhood_cleansed.value_counts().to_dict(),
           "source_price_note":"Inside Airbnb price unit not independently verified; use supplied numeric listing price only as contextual display.",
           "sampling_note":"Deterministic heuristic English filter, not a validated language detector. All selected reviews and candidate pools fixed without model predictions.",
           "source_scrape_ids":sorted([str(x) for x in L.scrape_id.dropna().unique()]),
           "review_date_max":S.date.max(),"review_date_min":S.date.min()}
    write_json(out/"dataset_manifest.json",stats)
    print(json.dumps(stats,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
