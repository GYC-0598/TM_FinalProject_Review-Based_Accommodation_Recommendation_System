"""Draw experiment 1 figures from statistical CSV outputs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statistics_common import OUTPUT, METHODS, DISPLAY, read_csv


def save(fig,out,name):
    fig.tight_layout(); fig.savefig(out/name,dpi=180,bbox_inches='tight'); plt.close(fig)


def plot(out,k):
    paired=read_csv(out/'paired_ndcg.csv'); paired=paired[paired.k.eq(k)]
    summary=read_csv(out/'descriptive_statistics.csv'); summary=summary[summary.k.eq(k)&summary.analysis.eq('all_cases')].set_index('method').loc[METHODS]
    tests=read_csv(out/'hypothesis_tests.csv'); tests=tests[tests.k.eq(k)&tests.analysis.eq('all_cases')]
    if paired.empty: raise ValueError(f'No results for k={k}')
    labels=[DISPLAY[m] for m in METHODS]; x=np.arange(len(METHODS)); means=summary.mean_ndcg.to_numpy()
    fig,ax=plt.subplots(figsize=(6.5,4)); ax.bar(x,means,yerr=np.maximum(0,np.array([means-summary.bootstrap_ci_low,summary.bootstrap_ci_high-means])),capsize=5); ax.set_xticks(x,labels); ax.set_ylim(0,1.05); ax.set_ylabel(f'Mean NDCG@{k}'); ax.set_title('Mean NDCG (95% bootstrap CI)'); save(fig,out,f'mean_ndcg_k{k}.png')
    fig,ax=plt.subplots(figsize=(6.5,4)); ax.boxplot([paired[m].to_numpy() for m in METHODS]); ax.set_xticks(x+1,labels); ax.set_ylim(0,1.05); ax.set_ylabel(f'NDCG@{k}'); ax.set_title('Case-level NDCG distribution'); save(fig,out,f'ndcg_boxplot_k{k}.png')
    pairs=[('tfidf_minus_rating','TF-IDF − Rating'),('bert_minus_rating','BERT − Rating')]
    fig,ax=plt.subplots(figsize=(11,4.6)); xx=np.arange(len(paired));
    for i,(col,label) in enumerate(pairs): ax.bar(xx+(i-.5)*.38,paired[col],width=.38,label=label)
    ax.axhline(0,linewidth=.8); ax.set_xticks(xx,paired.case_id,rotation=60,ha='right'); ax.set_ylabel(f'NDCG@{k} difference'); ax.legend(); ax.set_title('Paired improvement by preference case'); save(fig,out,f'case_difference_k{k}.png')
    for col,label in pairs:
        fig,ax=plt.subplots(figsize=(6,4)); ax.hist(paired[col],bins='auto',edgecolor='black'); ax.axvline(0,linestyle='--'); ax.set_xlabel('Paired difference'); ax.set_ylabel('Cases'); ax.set_title(label); save(fig,out,f'hist_{col}_k{k}.png')
        fig,ax=plt.subplots(figsize=(5,4)); stats.probplot(paired[col],dist='norm',plot=ax); ax.set_title(f'Q-Q plot: {label}'); save(fig,out,f'qq_{col}_k{k}.png')
    fig,ax=plt.subplots(figsize=(7,3.5)); yy=np.arange(len(tests)); m=tests.mean_difference.to_numpy();
    ax.errorbar(m,yy,xerr=np.maximum(0,np.array([m-tests.bootstrap_ci_low,tests.bootstrap_ci_high-m])),fmt='o',capsize=4); ax.axvline(0,linestyle='--'); ax.set_yticks(yy,[f'{DISPLAY[a]} − {DISPLAY[b]}' for a,b in zip(tests.method_a,tests.method_b)]); ax.invert_yaxis(); ax.set_xlabel(f'Mean NDCG@{k} difference'); ax.set_title('Paired percentile bootstrap 95% CI'); save(fig,out,f'confidence_intervals_k{k}.png')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-dir',type=Path,default=OUTPUT/'experiment_1'); p.add_argument('--k',type=int,nargs='+',choices=[5,10],default=[5,10]); args=p.parse_args()
    for k in args.k: plot(args.output_dir,k)
    print(f'Figures saved to {args.output_dir}')
