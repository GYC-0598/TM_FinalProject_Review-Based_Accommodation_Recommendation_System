"""Rank each pre-fixed candidate pool with rating, TF-IDF ACSA and BERT ACSA profiles."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from recommendation_common import ASPECTS, WEIGHT_COLS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',default='./output/recommendation')
    p.add_argument('--methods',nargs='+',choices=['rating','tfidf','bert'],default=['rating','tfidf','bert'])
    p.add_argument('--scope',choices=['evaluation','all'],default='evaluation',help='evaluation: 10 fixed candidates/case for NDCG; all: all selected listings for demo (do NOT use for NDCG)')
    args=p.parse_args();out=Path(args.output_dir)
    L=pd.read_csv(out/'selected_listings.csv',dtype={'listing_id':'string'},encoding='utf-8-sig')
    P=pd.read_csv(out/'evaluation_candidates.csv',dtype={'listing_id':'string'},encoding='utf-8-sig')
    C=pd.read_csv(out/'preference_cases.csv',encoding='utf-8-sig')
    features={}
    for method in args.methods:
        if method=='rating':continue
        path=out/f'profiles_{method}.csv'
        if not path.exists():p.error(f'No {path}; run build_absa_profiles.py --backend {method}')
        features[method]=pd.read_csv(path,dtype={'listing_id':'string'},encoding='utf-8-sig')
    
    if args.scope=='all':
        P=C[['case_id']].merge(L[['listing_id']],how='cross')
    full=P.merge(C,on='case_id',how='left',validate='many_to_one').merge(L,on='listing_id',how='left',validate='many_to_one')
    if full.rating.isna().any():raise ValueError('Missing overall rating for a candidate listing')
    all_rows=[]
    for method in args.methods:
        data=full.copy()
        if method=='rating':
            data['score']=data['rating'].astype(float)/5.0
        else:
            data=data.merge(features[method],on='listing_id',how='left',validate='many_to_one')
            if data[[a.lower().replace('-','_')+'_score' for a in ASPECTS]].isna().any().any():
                raise ValueError(f'Incomplete {method} profiles: every candidate must be scored')
            weighted=sum(data[WEIGHT_COLS[a]]*data[a.lower().replace('-','_')+'_score'] for a in ASPECTS)
            total_weights=sum(data[WEIGHT_COLS[a]] for a in ASPECTS)
            if (total_weights<=0).any():raise ValueError('All-zero preference weights are invalid')
            data['score']=weighted/total_weights
        data['method']=method
        data=data.sort_values(['case_id','score','listing_id'],ascending=[True,False,True],kind='mergesort')
        data['rank']=data.groupby('case_id').cumcount()+1
        all_rows.append(data[['case_id','method','rank','listing_id','score','rating','name']])
    ranking=pd.concat(all_rows,ignore_index=True)
    suffix='_all' if args.scope=='all' else ''
    ranking.to_csv(out/f'recommendation_rankings{suffix}.csv',index=False,encoding='utf-8-sig')
    ranking[ranking['rank']<=5].to_csv(out/f'recommendation_top5{suffix}.csv',index=False,encoding='utf-8-sig')
    print(f'Wrote {len(ranking)} ranked rows ({len(args.methods)} methods × {len(C)} cases × {P.groupby("case_id").size().iloc[0]} candidate listings)')

if __name__=='__main__':main()
