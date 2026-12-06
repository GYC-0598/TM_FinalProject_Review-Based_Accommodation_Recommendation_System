"""Draw experiment 2 figures from statistical CSV outputs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statistics_common import OUTPUT, DISPLAY, read_csv


def save(fig,out,name):
    fig.tight_layout(); fig.savefig(out/name,dpi=180,bbox_inches='tight'); plt.close(fig)


def title(a): return DISPLAY.get(a,a.replace('_',' ').title())


def plot(out):
    data=read_csv(out/'listing_analysis.csv',ids=['listing_id']); sample=data[data.included.astype(str).str.lower().eq('true')]
    spearman=read_csv(out/'spearman_results.csv'); aspects=spearman.aspect.tolist()
    coefs=read_csv(out/'regression_results.csv').dropna(subset=['aspect']); diag=read_csv(out/'diagnostics.csv',ids=['listing_id']); vif=read_csv(out/'vif.csv'); coverage=read_csv(out/'aspect_coverage.csv')
    if sample.empty: raise ValueError('No included sample')
    fig,ax=plt.subplots(figsize=(6,4)); ax.hist(sample.rating,bins='auto',edgecolor='black'); ax.set_xlabel('Overall rating (stars)'); ax.set_ylabel('Listings'); ax.set_title(f'Overall rating distribution (n={len(sample)})'); save(fig,out,'rating_distribution.png')
    fig,ax=plt.subplots(figsize=(8,4)); ax.boxplot([sample[f'{a}_score'] for a in aspects]); ax.set_xticks(range(1,len(aspects)+1),[title(a) for a in aspects],rotation=20); ax.set_ylabel('Aspect score'); ax.set_ylim(0,1); save(fig,out,'aspect_boxplot.png')
    for a in aspects:
        fig,ax=plt.subplots(figsize=(5.5,4)); ax.scatter(sample[f'{a}_score'],sample.rating,alpha=.65); ax.set_xlabel(f'{title(a)} score'); ax.set_ylabel('Overall rating (stars)'); r=spearman[spearman.aspect.eq(a)].iloc[0]; ax.set_title(f'{title(a)} vs rating: Spearman rho={r.rho:.3f}'); save(fig,out,f'scatter_{a}.png')
    matrix=read_csv(out/'correlation_matrix.csv').set_index('variable'); labs=['Rating']+[title(a) for a in aspects]; fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(matrix.to_numpy(),vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(labs)),labs,rotation=35,ha='right'); ax.set_yticks(range(len(labs)),labs)
    for i in range(len(labs)):
        for j in range(len(labs)): ax.text(j,i,f'{matrix.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(matrix.iloc[i,j])>.65 else 'black',fontsize=9)
    fig.colorbar(im,ax=ax,label='Spearman rho'); ax.set_title('Spearman correlation matrix'); save(fig,out,'correlation_heatmap.png')
    fig,ax=plt.subplots(figsize=(7,4)); y=np.arange(len(coefs)); m=coefs.coefficient.to_numpy(); ax.errorbar(m,y,xerr=np.maximum(0,np.array([m-coefs.ci_low,coefs.ci_high-m])),fmt='o',capsize=4); ax.axvline(0,linestyle='--'); ax.set_yticks(y,[title(a) for a in coefs.aspect]); ax.invert_yaxis(); ax.set_xlabel('Rating change per 1 SD higher aspect score'); ax.set_title('OLS coefficients (HC3 95% CI)'); save(fig,out,'coefficient_plot.png')
    fig,ax=plt.subplots(figsize=(7,4)); ax.barh([title(a) for a in coefs.aspect],coefs.partial_r2); ax.invert_yaxis(); ax.set_xlabel('Partial R²'); ax.set_title('Additional explained residual variation'); save(fig,out,'partial_r2_plot.png')
    fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(diag.fitted,diag.residual,alpha=.7); ax.axhline(0,linestyle='--'); ax.set_xlabel('Fitted rating'); ax.set_ylabel('Residual'); ax.set_title('Residuals vs fitted'); save(fig,out,'residual_vs_fitted.png')
    fig,ax=plt.subplots(figsize=(5,4)); stats.probplot(diag.residual,dist='norm',plot=ax); ax.set_title('Residual Q-Q plot'); save(fig,out,'residual_qqplot.png')
    fig,ax=plt.subplots(figsize=(8,4)); xx=np.arange(len(diag)); ax.vlines(xx,0,diag.cooks_distance); ax.axhline(4/len(diag),linestyle='--',label='4/n screening threshold'); ax.legend(); ax.set_xlabel('Listing index (sorted ID)'); ax.set_ylabel("Cook's distance"); ax.set_title('Influential observations'); save(fig,out,'cooks_distance.png')
    fig,ax=plt.subplots(figsize=(7,4)); ax.barh([title(a) for a in vif.aspect],vif.vif); ax.invert_yaxis(); ax.axvline(5,linestyle='--',label='VIF=5 reference'); ax.legend(); ax.set_xlabel('VIF'); save(fig,out,'vif_plot.png')
    fig,ax=plt.subplots(figsize=(7,4)); ax.barh([title(a) for a in coverage.aspect],coverage.n_evidence_score); ax.invert_yaxis(); ax.set_xlim(0,coverage.n_total.max()*1.05); ax.set_xlabel('Listings with nonmissing score and positive/negative evidence'); ax.set_title('Aspect evidence coverage'); save(fig,out,'aspect_coverage.png')
    fig,ax=plt.subplots(figsize=(7,4)); y=np.arange(len(spearman)); m=spearman.rho.to_numpy(); ax.errorbar(m,y,xerr=np.maximum(0,np.array([m-spearman.ci_low,spearman.ci_high-m])),fmt='o',capsize=4); ax.axvline(0,linestyle='--'); ax.set_yticks(y,[title(a) for a in spearman.aspect]); ax.invert_yaxis(); ax.set_xlabel('Spearman rho'); ax.set_title('Spearman correlation (95% bootstrap CI)'); save(fig,out,'spearman_ci_plot.png')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-dir',type=Path,default=OUTPUT/'experiment_2'); p.add_argument('--sensitivity',action='store_true'); args=p.parse_args(); plot(args.output_dir)
    if args.sensitivity:
        for sub in sorted((args.output_dir/'sensitivity').glob('*/')):
            if (sub/'model_metrics.csv').is_file(): plot(sub)
    print(f'Figures saved to {args.output_dir}')
