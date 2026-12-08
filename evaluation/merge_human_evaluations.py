"""Validate human evaluation sheets, combine overlapping judgments, produce NDCG ground truth.

The sheets must be BLIND: do not add model scores, predicted aspect labels, or overall ratings.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from recommendation.recommendation_common import write_json


def load_sheet(path, reviewer_id):
    df=pd.read_csv(path,dtype={'listing_id':'string','case_id':'string'},encoding='utf-8-sig',keep_default_na=False)
    required={'case_id','listing_id','relevance'}
    if not required.issubset(df): raise ValueError(f'{path} missing {required-set(df)}')
    if df[['case_id','listing_id']].duplicated().any():raise ValueError(f'{path} contains duplicate case/listing pairs')
    bad=[];good=[]
    for row in df.itertuples(index=False):
        val=str(row.relevance).strip()
        try: r=float(val)
        except ValueError:bad.append((row.case_id,row.listing_id,val));continue
        if not np.isfinite(r) or r<0 or r>3 or abs(r-round(r))>1e-8:
            bad.append((row.case_id,row.listing_id,val));continue
        good.append({'case_id':str(row.case_id),'listing_id':str(row.listing_id),
                     'relevance':int(round(r)),'reviewer_sheet':reviewer_id})
    if bad:raise ValueError(f'{path}: {len(bad)} missing/invalid relevance values. Example {bad[:5]}; use integer 0,1,2,3')
    return pd.DataFrame(good)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',default='./output/recommendation')
    p.add_argument('--human-A',default=None)
    p.add_argument('--human-B',default=None)
    args=p.parse_args();out=Path(args.output_dir)
    A=load_sheet(Path(args.human_A or out/'human_evaluation_A.csv'),'A')
    B=load_sheet(Path(args.human_B or out/'human_evaluation_B.csv'),'B')
    all_p=pd.read_csv(out/'evaluation_candidates.csv',dtype={'listing_id':'string','case_id':'string'},encoding='utf-8-sig')
    gold_keys=set(zip(all_p.case_id,all_p.listing_id))
    if len(gold_keys)!=len(all_p):raise ValueError('evaluation_candidates.csv has duplicate pairs')
    joined=pd.concat([A,B],ignore_index=True)
    keys=set(zip(joined.case_id,joined.listing_id))
    if keys-gold_keys:raise ValueError(f'Human sheets have {len(keys-gold_keys)} unknown candidate pairs')
    if gold_keys-keys:raise ValueError(f'Human sheets are missing {len(gold_keys-keys)} candidate pairs')
    grouped=joined.groupby(['case_id','listing_id']).relevance
    label_df=grouped.agg(['mean','count','min','max']).reset_index()
    label_df=label_df.rename(columns={'mean':'relevance','count':'n_raters','min':'rating_min','max':'rating_max'})
    discord=label_df[(label_df.n_raters>1)&((label_df.rating_max-label_df.rating_min)>=2)]
    discord.to_csv(out/'human_disagreements.csv',index=False,encoding='utf-8-sig')
    if len(discord):
        raise ValueError(f'{len(discord)} double-rated pairs disagree by 2+ points. Review human_disagreements.csv and reconcile the two sheets before calculating NDCG.')
    label_df=all_p.merge(label_df,on=['case_id','listing_id'],how='left',validate='one_to_one')
    label_df[['case_id','listing_id','relevance','n_raters','rating_min','rating_max']].to_csv(
        out/'relevance_labels.csv',index=False,encoding='utf-8-sig')
    overlap=label_df[label_df.n_raters>1]
    write_json(out/'human_evaluation_stats.json',{
        'unique_case_listing_pairs':len(label_df), 'total_ratings':len(joined),
        'double_annotated_pairs':len(overlap),
        'double_annotated_exact_agreement':float((overlap.rating_min==overlap.rating_max).mean()) if len(overlap) else None,
        'double_annotated_mean_absolute_difference':float((overlap.rating_max-overlap.rating_min).mean()) if len(overlap) else None,
        'ground_truth_method':'mean of independent 0..3 human judgments for overlapping pairs; single human label otherwise',
        'major_disagreements_resolved':True})
    print(f'Created relevance_labels.csv with {len(label_df)} fully rated candidate pairs')

if __name__=='__main__':main()
