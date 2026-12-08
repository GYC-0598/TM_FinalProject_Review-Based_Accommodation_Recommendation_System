"""Plot mean offline NDCG@K per recommendation method after genuine human evaluation."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',default='./output/recommendation')
    p.add_argument('--k',type=int,default=5)
    p.add_argument('--bootstrap',type=int,default=5000)
    p.add_argument('--seed',type=int,default=20261201)
    args=p.parse_args();out=Path(args.output_dir)
    data=pd.read_csv(out/'ndcg_by_case.csv')
    data=data[data.k==args.k]
    if data.empty:raise ValueError(f'No NDCG@{args.k} rows; run python -m evaluation.evaluate_ndcg first')
    rng=np.random.default_rng(args.seed)
    methods=[];means=[];lower=[];upper=[]
    for method,rows in data.groupby('method',sort=True):
        x=rows.ndcg.to_numpy(dtype=float)
        bs=rng.choice(x,(args.bootstrap,len(x)),replace=True).mean(axis=1)
        ci=np.quantile(bs,[.025,.975]);mean=float(x.mean())
        methods.append(method);means.append(mean);lower.append(mean-ci[0]);upper.append(ci[1]-mean)
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    ax.bar(methods,means,yerr=[lower,upper],capsize=6)
    ax.set_ylim(0,1.05);ax.set_ylabel(f'Mean NDCG@{args.k}')
    ax.set_title('Accommodation recommendation ranking comparison')
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    target=out/f'ndcg_comparison_k{args.k}.png'
    fig.savefig(target,dpi=180)
    plt.close(fig)
    print(f'Wrote {target} (95% bootstrap confidence intervals across cases)')

if __name__=='__main__':main()
