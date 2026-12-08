"""Evaluate each method on same completely judged candidate pool; compute paired case-level CIs."""
from __future__ import annotations
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from recommendation.recommendation_common import ndcg_at_k, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',default='./output/recommendation')
    p.add_argument('--k',type=int,nargs='+',default=[5,10])
    p.add_argument('--bootstrap',type=int,default=5000)
    p.add_argument('--seed',type=int,default=20261201)
    p.add_argument('--label-source',default='human judgments')
    args=p.parse_args();out=Path(args.output_dir)
    R=pd.read_csv(out/'recommendation_rankings.csv',dtype={'listing_id':'string','case_id':'string'},encoding='utf-8-sig')
    G=pd.read_csv(out/'relevance_labels.csv',dtype={'listing_id':'string','case_id':'string'},encoding='utf-8-sig')
    C=pd.read_csv(out/'evaluation_candidates.csv',dtype={'listing_id':'string','case_id':'string'},encoding='utf-8-sig')
    if (len(G)!=len(C)) or G[['case_id','listing_id']].duplicated().any():
        raise ValueError('Gold must contain one unique judgment for every evaluation_candidates.csv pair')
    if not set(zip(G.case_id,G.listing_id))==set(zip(C.case_id,C.listing_id)):
        raise ValueError('Gold labels do not match the fixed evaluation pool')
    if not G.relevance.between(0,3).all() or G.relevance.isna().any():raise ValueError('Gold relevance must be 0..3 for all candidate pairs')
    if R[['case_id','method','listing_id']].duplicated().any():raise ValueError('Duplicate ranked candidate')
    method_set=sorted(R.method.unique());cases=sorted(C.case_id.unique())
    records=[]
    for method in method_set:
        for case in cases:
            group=R[(R.method==method)&(R.case_id==case)].sort_values('rank')
            truth=G[G.case_id==case]
            if len(group)!=len(truth) or set(group.listing_id)!=set(truth.listing_id):
                raise ValueError(f'Incomplete ranking for method={method} case={case}: rankings must cover ALL judged candidates')
            if group['rank'].astype(int).tolist()!=list(range(1,len(group)+1)):
                raise ValueError(f'Ranks invalid: {method} {case}')
            rel_map=dict(zip(truth.listing_id,truth.relevance))
            rel=[float(rel_map[lid]) for lid in group.listing_id]
            for k in args.k:
                if k>len(group):raise ValueError(f'k={k} exceeds candidates={len(group)} for {case}')
                records.append({'case_id':case,'method':method,'k':k,'ndcg':ndcg_at_k(rel,list(truth.relevance),k)})
    result=pd.DataFrame(records);result.to_csv(out/'ndcg_by_case.csv',index=False,encoding='utf-8-sig')
    summary=result.groupby(['method','k']).ndcg.agg(['mean','std','count']).reset_index()
    summary=summary.rename(columns={'mean':'mean_ndcg','std':'std_ndcg','count':'n_cases'})
    summary.to_csv(out/'ndcg_summary.csv',index=False,encoding='utf-8-sig')
    comparisons=[];rng=np.random.default_rng(args.seed)
    for k in args.k:
        matrix=result[result.k==k].pivot(index='case_id',columns='method',values='ndcg')
        for a,b in itertools.combinations(method_set,2):
            differences=(matrix[a]-matrix[b]).to_numpy()
            bs=rng.choice(differences,(args.bootstrap,len(differences)),replace=True).mean(axis=1)
            low,high=np.quantile(bs,[.025,.975])
            # Wilcoxon paired nonparametric test is exploratory; repeated listings may induce dependence.
            try:
                from scipy.stats import wilcoxon
                pvalue=float(wilcoxon(differences).pvalue) if np.any(abs(differences)>1e-12) else 1.0
            except (ImportError,ValueError):pvalue=None
            comparisons.append({'k':k,'method_a':a,'method_b':b,
                                'mean_difference_a_minus_b':float(differences.mean()),
                                'bootstrap_95ci_low':float(low),'bootstrap_95ci_high':float(high),
                                'wilcoxon_p_exploratory':pvalue,'n_cases':len(differences)})
    pd.DataFrame(comparisons,columns=['k','method_a','method_b','mean_difference_a_minus_b',
      'bootstrap_95ci_low','bootstrap_95ci_high','wilcoxon_p_exploratory','n_cases']).to_csv(
       out/'ndcg_pairwise_comparison.csv',index=False,encoding='utf-8-sig')
    write_json(out/'ndcg_evaluation_notes.json', {
        'methods':method_set,'k_values':args.k,'cases':len(cases),
        'pooling':'Same pre-fixed 10 candidates per case, with complete relevance labels.',
        'label_source':args.label_source,
        'statistics':'Paired-case bootstrap 95% CI and exploratory Wilcoxon; candidate reuse across cases may violate independence.',
        'caution':'Offline judged preference relevance is NOT verified customer satisfaction or booking performance.',
    })
    print(summary.to_string(index=False))
    if comparisons: print('\nPairwise differences written to ndcg_pairwise_comparison.csv')

if __name__=='__main__':main()
