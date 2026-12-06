"""Experiment 1: case-paired NDCG comparisons and sensitivity checks."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statistics_common import (INPUT, OUTPUT, SEED, BOOTSTRAP, ALPHA, METHODS,
    read_csv, numeric, unique, write_csv, metadata, holm, validate_settings)

KEYS = ['case_id', 'listing_id']
COMPARISONS = [('tfidf','rating'), ('bert','rating'), ('bert','tfidf')]
TOL = 1e-12


def dcg(values, k):
    values = np.asarray(values, dtype=float)[:k]
    return float(np.sum(np.expm1(np.log(2)*values) / np.log2(np.arange(2, len(values)+2))))


def load_inputs(folder):
    paths = [folder / f for f in ['evaluation_candidates.csv','relevance_labels.csv','recommendation_rankings.csv','ndcg_by_case.csv']]
    candidates = read_csv(paths[0], KEYS, KEYS)
    gold = numeric(read_csv(paths[1], KEYS+['relevance'], KEYS), ['relevance'])
    ranks = numeric(read_csv(paths[2], KEYS+['method','rank'], KEYS), ['rank'])
    ndcg = numeric(read_csv(paths[3], ['case_id','method','k','ndcg'], ['case_id']), ['k','ndcg'])
    unique(candidates, KEYS, 'candidates'); unique(gold, KEYS, 'gold')
    unique(ranks, KEYS+['method'], 'rankings'); unique(ndcg, ['case_id','method','k'], 'NDCG')
    def keys(df): return set(df[KEYS].itertuples(index=False, name=None))
    if keys(candidates) != keys(gold): raise ValueError('Gold does not match the fixed candidate pool')
    if not gold.relevance.between(0,3).all(): raise ValueError('Relevance must be in [0,3]')
    cases = sorted(candidates.case_id.unique())
    if len(cases) != 20 or not candidates.groupby('case_id').size().eq(10).all():
        raise ValueError('This spec expects 20 cases with 10 candidates each')
    if set(ranks.method) != set(METHODS) or set(ndcg.method) != set(METHODS):
        raise ValueError('Expected exactly rating, tfidf, bert')
    if set(ndcg.k) != {5,10} or set(ndcg.case_id) != set(cases):
        raise ValueError('Expected NDCG@5 and @10 for all 20 cases')
    if len(ndcg) != 120 or not ndcg.ndcg.between(-TOL,1+TOL).all():
        raise ValueError('Expected 120 valid NDCG rows')
    for method in METHODS:
        if keys(ranks[ranks.method.eq(method)]) != keys(candidates):
            raise ValueError(f'{method}: ranking pool differs from candidates')
    zero = gold.groupby('case_id').relevance.max().eq(0)
    lookup = ndcg.set_index(['case_id','method','k']).ndcg
    # Check existing NDCG against the exact same ranks and relevance (including fractional labels).
    for case in cases:
        truth = gold[gold.case_id.eq(case)].set_index('listing_id').relevance
        for method in METHODS:
            order = ranks[ranks.case_id.eq(case)&ranks.method.eq(method)].sort_values('rank')
            if not np.array_equal(order['rank'].to_numpy(), np.arange(1,11)):
                raise ValueError(f'Invalid ranks: {case}, {method}')
            ordered = truth.loc[order.listing_id].to_numpy()
            for k in [5,10]:
                ideal = dcg(sorted(truth, reverse=True), k)
                expected = dcg(ordered,k)/ideal if ideal > 0 else 0.
                if not np.isclose(lookup.loc[(case,method,k)], expected, rtol=1e-10, atol=1e-12):
                    raise ValueError(f'Stale NDCG: {case}, {method}, k={k}; rerun evaluate_ndcg.py')
    return ndcg, zero, paths


def comparison(matrix, a, b, indices, alternative, analysis, k):
    d = (matrix[a] - matrix[b]).to_numpy(float, copy=True)
    d[np.abs(d)<=TOL] = 0
    n = len(d)
    mean = float(d.mean()); sd = float(d.std(ddof=1)) if n>1 else np.nan
    if n < 2 or sd <= TOL:
        # t statistic is undefined for a zero-variance sample; don't manufacture a p-value.
        t = p = np.nan
        status = 'undefined_t_test_zero_variance_or_small_n'
    else:
        res = stats.ttest_1samp(d, 0, alternative=alternative)
        t, p = float(res.statistic), float(res.pvalue); status = 'ok'
    wilcoxon = 1.0 if np.all(d==0) else float(stats.wilcoxon(d, alternative='two-sided').pvalue)
    low, high = np.quantile(d[indices].mean(axis=1), [0.025,0.975])
    return dict(analysis=analysis,k=k,method_a=a,method_b=b,comparison=f'{a}_minus_{b}',n_cases=n,
        mean_difference=mean,median_difference=float(np.median(d)),std_difference=sd,
        wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),
        bootstrap_ci_low=low,bootstrap_ci_high=high,t_statistic=t,df=n-1,
        t_alternative=alternative,t_p_raw=p,t_p_holm=np.nan,holm_family='',
        wilcoxon_p_two_sided=wilcoxon,test_status=status)


def run(args):
    validate_settings(args.bootstrap,args.seed)
    ndcg, zero, paths = load_inputs(args.input_dir)
    rows, summaries, tests = [], [], []
    rng = np.random.default_rng(args.seed)
    for k in [5,10]:
        wide = ndcg[ndcg.k.eq(k)].pivot(index='case_id', columns='method', values='ndcg')[METHODS].sort_index()
        table = wide.copy(); table.insert(0,'k',k); table['all_zero_relevance'] = zero.reindex(table.index).to_numpy()
        for a,b in COMPARISONS: table[f'{a}_minus_{b}'] = table[a]-table[b]
        rows.append(table.reset_index())
        for analysis, subset in [('all_cases',wide),('exclude_all_zero',wide.loc[~zero.reindex(wide.index)])]:
            if analysis == 'exclude_all_zero' and not zero.any(): continue
            n = len(subset)
            if not n: continue
            # Shared resampling indices preserve all three scores from each sampled case.
            indices = rng.integers(0,n,size=(args.bootstrap,n))
            for method in METHODS:
                vals = subset[method].to_numpy(float)
                lo,hi = np.quantile(vals[indices].mean(axis=1), [.025,.975])
                summaries.append(dict(analysis=analysis,k=k,method=method,n_cases=n,mean_ndcg=vals.mean(),std_ndcg=vals.std(ddof=1) if n>1 else np.nan,median_ndcg=np.median(vals),min_ndcg=vals.min(),max_ndcg=vals.max(),bootstrap_ci_low=lo,bootstrap_ci_high=hi))
            for a,b in COMPARISONS:
                # Only the two k=5 vs Rating comparisons are primary one-sided tests.
                alt='greater' if k==5 and b=='rating' else 'two-sided'
                tests.append(comparison(subset,a,b,indices,alt,analysis,k))
    paired = pd.concat(rows,ignore_index=True)
    results = pd.DataFrame(tests)
    for label in results.analysis.unique():
        mask = results.analysis.eq(label)&results.k.eq(5)&results.method_b.eq('rating')
        results.loc[mask,'t_p_holm'] = holm(results.loc[mask,'t_p_raw'])
        results.loc[mask,'holm_family'] = f'{label}: two NDCG@5 model-vs-rating tests'
    results['reject_h0_holm'] = results.t_p_holm.map(lambda p: bool(p<=ALPHA) if pd.notna(p) else None)
    results['role'] = np.where(results.analysis.ne('all_cases'),'sensitivity',np.where(results.k.eq(5)&results.method_b.eq('rating'),'primary','secondary_exploratory'))
    write_csv(paired,args.output_dir,'paired_ndcg.csv')
    write_csv(pd.DataFrame(summaries),args.output_dir,'descriptive_statistics.csv')
    write_csv(results,args.output_dir,'hypothesis_tests.csv')
    write_csv(zero.rename('all_zero_relevance').reset_index(),args.output_dir,'case_flags.csv')
    metadata(args.output_dir,paths,seed=args.seed,bootstrap=args.bootstrap,alpha=ALPHA,n_cases=len(zero),all_zero_cases=zero[zero].index.tolist(),
        sensitivity_status=('not estimable: all cases have zero relevance' if zero.all() else 'computed' if zero.any() else 'not needed: no all-zero cases'),
        notes=['Primary: one-sided paired t tests at k=5; Holm over two p values.', 'Secondary: two-sided t tests; no confirmatory correction.', 'Wilcoxon is two-sided, exploratory; CI is two-sided percentile bootstrap, not multiplicity-adjusted.', 'Repeated listings and designed cases limit generalization and independence.'])
    print(results[results.role.eq('primary')][['comparison','n_cases','mean_difference','t_p_raw','t_p_holm','bootstrap_ci_low','bootstrap_ci_high']].to_string(index=False))
    print(f'Experiment 1 saved to {args.output_dir}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=INPUT)
    p.add_argument('--output-dir',type=Path,default=OUTPUT/'experiment_1')
    p.add_argument('--bootstrap',type=int,default=BOOTSTRAP); p.add_argument('--seed',type=int,default=SEED)
    run(p.parse_args())

if __name__=='__main__': main()
