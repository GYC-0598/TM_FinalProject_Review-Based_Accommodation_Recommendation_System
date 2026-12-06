"""Experiment 2: aspect scores vs. listing rating, correlation and robust OLS."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statistics_common import (INPUT, OUTPUT, SEED, BOOTSTRAP, ALPHA, ASPECTS, MAIN_ASPECTS,
    read_csv, numeric, unique, write_csv, write_json, metadata, holm, describe, validate_settings)


def load_data(folder, model):
    paths = [folder/'selected_listings.csv', folder/f'profiles_{model}.csv']
    listings = read_csv(paths[0], ['listing_id','rating'], ['listing_id'])[['listing_id','rating']].copy()
    cols = [f'{a}_{suffix}' for a in ASPECTS for suffix in ['score','opinion_count']]
    profiles = read_csv(paths[1], ['listing_id']+cols, ['listing_id'])[['listing_id']+cols].copy()
    unique(listings,['listing_id'],'listings'); unique(profiles,['listing_id'],'profiles')
    if set(listings.listing_id)!=set(profiles.listing_id):
        raise ValueError('Listing IDs and profile IDs do not match exactly')
    if len(listings)!=100: raise ValueError('This spec expects 100 listings')
    data = listings.merge(profiles,on='listing_id',validate='one_to_one').sort_values('listing_id').reset_index(drop=True)
    numeric(data,['rating']+cols,allow_missing=True)
    if not data.rating.dropna().between(0,5).all(): raise ValueError('Rating outside [0,5]')
    for a in ASPECTS:
        score, count = f'{a}_score', f'{a}_opinion_count'
        c = data[count].dropna()
        if not (c.ge(0)&c.eq(np.floor(c))).all(): raise ValueError(f'Invalid {count}')
        if not data[score].dropna().between(0,1).all(): raise ValueError(f'Invalid {score}')
        data[f'{a}_raw_score']=data[score]
        data.loc[data[count].isna()|data[count].eq(0),score]=np.nan
    return data, paths


def eligible(data, aspects, threshold):
    ok = data.rating.notna()
    for a in aspects:
        ok &= data[f'{a}_opinion_count'].ge(threshold)&data[f'{a}_score'].notna()
    return ok


def bootstrap_spearman(x, y, indices):
    # Re-rank within every paired listing resample; average ranks correctly handle ties.
    xr = stats.rankdata(x[indices],axis=1); yr = stats.rankdata(y[indices],axis=1)
    xr -= xr.mean(axis=1,keepdims=True); yr -= yr.mean(axis=1,keepdims=True)
    denom = np.sqrt((xr*xr).sum(axis=1)*(yr*yr).sum(axis=1))
    valid = denom > 0
    values = (xr[valid]*yr[valid]).sum(axis=1)/denom[valid]
    if not len(values): return np.nan,np.nan,0
    lo,hi = np.quantile(values,[.025,.975]); return lo,hi,int(valid.sum())


def analyze(data, paths, out, model_name, aspects, threshold, n_boot, seed, allowed_ids=None, label='main'):
    out.mkdir(parents=True,exist_ok=True)
    df = data.copy()
    ok = eligible(df,aspects,threshold)
    if allowed_ids is not None: ok &= df.listing_id.isin(allowed_ids)
    reasons=[]
    for row in df.itertuples(index=False):
        why=[]
        if pd.isna(row.rating): why.append('missing_rating')
        for a in aspects:
            c=getattr(row,f'{a}_opinion_count'); s=getattr(row,f'{a}_score')
            if pd.isna(c): why.append(f'{a}:missing_count')
            elif c<threshold: why.append(f'{a}:count_below_{threshold}')
            elif pd.isna(s): why.append(f'{a}:missing_score')
        if allowed_ids is not None and row.listing_id not in allowed_ids: why.append('outside_common_sample')
        reasons.append(';'.join(why))
    df['included']=ok; df['exclusion_reason']=reasons
    sample = df.loc[ok].copy(); n=len(sample)
    cols=[f'{a}_score' for a in aspects]; zcols=[f'z_{a}' for a in aspects]
    if n<=len(aspects)+1: raise ValueError(f'{label}: too few complete listings ({n})')
    sds=sample[cols].std(ddof=1)
    if (sds<=1e-12).any() or sample.rating.std(ddof=1)<=1e-12:
        raise ValueError(f'{label}: constant predictor or outcome; correlation/regression undefined')
    z=(sample[cols]-sample[cols].mean())/sds; z.columns=zcols
    for col in zcols:
        df[col]=np.nan; df.loc[ok,col]=z[col]
    write_csv(df,out,'listing_analysis.csv')
    steps=[{'stage':'matched_listings','n':len(df)}]; mask=df.rating.notna(); steps.append({'stage':'valid_rating','n':int(mask.sum())})
    for a in aspects:
        mask &= df[f'{a}_opinion_count'].ge(threshold)&df[f'{a}_score'].notna()
        steps.append({'stage':f'valid_{a}_count_and_score','n':int(mask.sum())})
    steps.append({'stage':'final_common_sample' if allowed_ids is not None else 'final_sample','n':n})
    write_csv(pd.DataFrame(steps),out,'sample_flow.csv')
    coverage=[]
    for a in ASPECTS:
        counts=df[f'{a}_opinion_count']; score=df[f'{a}_score']
        coverage.append({'aspect':a,'n_total':len(df),'n_zero_opinion':int(counts.eq(0).sum()),'n_missing_count':int(counts.isna().sum()),'n_evidence_score':int(score.notna().sum()),'n_at_threshold':int((counts.ge(threshold)&score.notna()).sum()),'mean_evidence_score':score.mean(),'std_evidence_score':score.std(),'mean_opinion_count':counts.mean()})
    write_csv(pd.DataFrame(coverage),out,'aspect_coverage.csv')
    write_csv(describe(sample,['rating']+cols+[f'{a}_opinion_count' for a in aspects]),out,'descriptive_statistics.csv')
    write_csv(describe(df,['rating']+[f'{a}_score' for a in ASPECTS]+[f'{a}_opinion_count' for a in ASPECTS]),out,'all_listing_descriptive.csv')
    corr=sample[['rating']+cols].corr(method='spearman'); write_csv(corr.rename_axis('variable').reset_index(),out,'correlation_matrix.csv')
    indices=np.random.default_rng(seed).integers(0,n,size=(n_boot,n)); correlations=[]
    y=sample.rating.to_numpy(float)
    for a,col in zip(aspects,cols):
        x=sample[col].to_numpy(float); res=stats.spearmanr(x,y,alternative='two-sided')
        lo,hi,valid=bootstrap_spearman(x,y,indices)
        correlations.append(dict(aspect=a,n=n,rho=float(res.statistic),p_raw=float(res.pvalue),ci_low=lo,ci_high=hi,bootstrap_valid=valid))
    ct=pd.DataFrame(correlations); ct['p_holm']=holm(ct.p_raw); ct['reject_h0_holm']=ct.p_holm.le(ALPHA)
    write_csv(ct,out,'spearman_results.csv')
    X=sm.add_constant(z,has_constant='add')
    if np.linalg.matrix_rank(X.to_numpy())<X.shape[1]: raise ValueError(f'{label}: rank-deficient design matrix')
    ols=sm.OLS(sample.rating,X).fit(); robust=ols.get_robustcov_results(cov_type='HC3',use_t=True)
    conf=robust.conf_int(); coefs=pd.DataFrame({'term':X.columns,'coefficient':robust.params,'robust_se':robust.bse,'t_statistic':robust.tvalues,'ci_low':conf[:,0],'ci_high':conf[:,1],'p_raw':robust.pvalues})
    coefs['p_holm']=np.nan; coefs.loc[1:,'p_holm']=holm(coefs.loc[1:,'p_raw']); coefs['reject_h0_holm']=coefs.p_holm.map(lambda p: bool(p<=ALPHA) if pd.notna(p) else None)
    partial=[]
    for a,col in zip(aspects,zcols):
        reduced=sm.OLS(sample.rating,X.drop(columns=col)).fit()
        val=(reduced.ssr-ols.ssr)/reduced.ssr if reduced.ssr>0 else np.nan
        partial.append(dict(aspect=a,term=col,sse_full=ols.ssr,sse_reduced=reduced.ssr,partial_r2=max(0.,val) if np.isfinite(val) else np.nan,n=n))
    part=pd.DataFrame(partial); write_csv(part,out,'partial_r2.csv')
    coefs=coefs.merge(part[['term','aspect','partial_r2']],on='term',how='left',validate='one_to_one'); write_csv(coefs,out,'regression_results.csv')
    restriction=np.column_stack([np.zeros(len(aspects)),np.eye(len(aspects))]); ftest=robust.f_test(restriction)
    summary={'analysis':label,'model':model_name,'aspects':aspects,'threshold':threshold,'n':n,'r_squared':float(ols.rsquared),'adjusted_r_squared':float(ols.rsquared_adj),'hc3_joint_f':float(ftest.fvalue),'hc3_joint_p':float(ftest.pvalue),'df_num':float(ftest.df_num),'df_denom':float(ftest.df_denom),'sse':float(ols.ssr),'outside_rating_range_fitted':int(((ols.fittedvalues<0)|(ols.fittedvalues>5)).sum())}
    write_csv(pd.DataFrame([{**summary,'aspects':','.join(aspects)}]),out,'model_metrics.csv')
    (out/'model_summary.txt').write_text(robust.summary(xname=list(X.columns)).as_text()+'\n\nHC3 joint F test: '+str(ftest)+'\n',encoding='utf-8')
    vif=pd.DataFrame({'term':zcols,'aspect':aspects,'vif':[variance_inflation_factor(X.to_numpy(),i) for i in range(1,X.shape[1])]}); write_csv(vif,out,'vif.csv')
    infl=ols.get_influence(); cook=infl.cooks_distance[0]
    diag=pd.DataFrame({'listing_id':sample.listing_id,'rating':sample.rating,'fitted':ols.fittedvalues,'residual':ols.resid,'studentized_residual':infl.resid_studentized_internal,'leverage':infl.hat_matrix_diag,'cooks_distance':cook,'cook_flag_4_over_n':cook>4/n}); write_csv(diag,out,'diagnostics.csv')
    metadata(out,paths,seed=seed,bootstrap=n_boot,alpha=ALPHA,**summary,notes=['Spearman and HC3 coefficient Holm families are separate; individual 95% CIs are not adjusted.', 'Z scores use sample SD (ddof=1); rating stays in stars.', 'Missing or zero evidence scores are NA, not 0.5.', 'Bootstrap resamples listing rows; stratified selection and model error limit inference.', 'Association, not causation.'])
    print(f'{label}: {n} listings, R²={ols.rsquared:.4f}, HC3 joint p={float(ftest.pvalue):.5g}')
    return summary, coefs, ct


def run(args):
    validate_settings(args.bootstrap,args.seed)
    if args.min_opinions<1: raise ValueError('min-opinions must be >=1')
    aspects=MAIN_ASPECTS if args.aspects==4 else ASPECTS[:6]
    data,paths=load_data(args.input_dir,args.model)
    if args.sensitivity and (args.model,args.aspects,args.min_opinions)!=('bert',4,1):
        raise ValueError('--sensitivity requires default primary configuration (bert,4,1)')
    main=analyze(data,paths,args.output_dir,args.model,aspects,args.min_opinions,args.bootstrap,args.seed)
    if args.sensitivity:
        tfidf,tpaths=load_data(args.input_dir,'tfidf')
        common=set(data.loc[eligible(data,MAIN_ASPECTS,1),'listing_id']) & set(tfidf.loc[eligible(tfidf,MAIN_ASPECTS,1),'listing_id'])
        strict=set(data.loc[eligible(data,MAIN_ASPECTS,3),'listing_id'])
        six=set(data.loc[eligible(data,ASPECTS[:6],1),'listing_id'])
        specs=[('bert_common_tfidf',data,paths+tpaths,'bert',MAIN_ASPECTS,1,common),('tfidf_common_bert',tfidf,tpaths+paths,'tfidf',MAIN_ASPECTS,1,common),('bert_threshold_3',data,paths,'bert',MAIN_ASPECTS,3,strict),('bert_four_on_six_sample',data,paths,'bert',MAIN_ASPECTS,1,six),('bert_six',data,paths,'bert',ASPECTS[:6],1,six)]
        metrics=[]; coeff=[]; corrs=[]; status=[]
        def collect(result):
            s,c,r=result; metrics.append({**s,'aspects':','.join(s['aspects'])}); coeff.append(c.assign(analysis=s['analysis'],n=s['n'])); corrs.append(r.assign(analysis=s['analysis']))
        collect(main)
        for label,d,p,m,a,t,ids in specs:
            try:
                result=analyze(d,p,args.output_dir/'sensitivity'/label,m,a,t,args.bootstrap,args.seed,ids,label)
                collect(result); status.append({'analysis':label,'status':'ok','n_eligible':len(ids)})
            except ValueError as e:
                status.append({'analysis':label,'status':str(e),'n_eligible':len(ids)}); print(f'Skipped {label}: {e}')
        dest=args.output_dir/'sensitivity'
        write_csv(pd.DataFrame(metrics),dest,'model_comparison.csv'); write_csv(pd.concat(coeff,ignore_index=True),dest,'coefficient_comparison.csv'); write_csv(pd.concat(corrs,ignore_index=True),dest,'spearman_comparison.csv'); write_csv(pd.DataFrame(status),dest,'status.csv')
    print(f'Experiment 2 saved to {args.output_dir}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=INPUT); p.add_argument('--output-dir',type=Path,default=OUTPUT/'experiment_2')
    p.add_argument('--bootstrap',type=int,default=BOOTSTRAP); p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--model',choices=['bert','tfidf'],default='bert'); p.add_argument('--aspects',type=int,choices=[4,6],default=4)
    p.add_argument('--min-opinions',type=int,default=1); p.add_argument('--sensitivity',action='store_true')
    run(p.parse_args())

if __name__=='__main__': main()
