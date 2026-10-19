#!/usr/bin/env python3

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment

TEACHING=['T1','T2','T3','T4','L1','L2','L3','L4','C1','C2','C3','C4']
GROUPS={'Technical':['T1','T2','T3','T4'], 'Literacy':['L1','L2','L3','L4'], 'Creativity':['C1','C2','C3','C4']}

def cronbach(x):
    x=np.asarray(x,dtype=float)
    v=np.var(x,axis=0,ddof=1);s=np.var(np.sum(x,axis=1),ddof=1)
    return (x.shape[1]/(x.shape[1]-1))*(1-v.sum()/s)

def kmo_bartlett(data):
    n,p=data.shape
    R=np.corrcoef(data,rowvar=False)
    inv=np.linalg.pinv(R)
    pc=-inv/np.sqrt(np.outer(np.diag(inv),np.diag(inv)))
    np.fill_diagonal(pc,0)
    r2=R.copy();np.fill_diagonal(r2,0)
    kmo=float((r2*r2).sum()/((r2*r2).sum()+(pc*pc).sum()))
    chi=-(n-1-(2*p+5)/6)*np.linalg.slogdet(R)[1]
    df=p*(p-1)//2
    return kmo,float(chi),df,float(stats.chi2.sf(chi,df))

def varimax(Phi, gamma=1., q=100, tol=1e-8):
    p,k=Phi.shape
    R=np.eye(k);old=0
    for _ in range(q):
        L=Phi@R
        U,s,Vh=np.linalg.svd(Phi.T@(L**3-(gamma/p)*L@np.diag(np.diag(L.T@L))))
        R=U@Vh
        if old and s.sum() < old*(1+tol):break
        old=s.sum()
    return Phi@R

def paf(X,k=3,itermax=100):
    R=np.corrcoef(X,rowvar=False)
    inv=np.linalg.pinv(R)
    h2=np.clip(1-1/np.diag(inv),.1,.99)
    for _ in range(itermax):
        reduced=R.copy();np.fill_diagonal(reduced,h2)
        eigen,U=np.linalg.eigh(reduced);idx=np.argsort(eigen)[::-1][:k]
        loading=U[:,idx]@np.diag(np.sqrt(np.maximum(eigen[idx],0)))
        new=np.clip(np.sum(loading**2,axis=1),.05,.98)
        if np.max(np.abs(new-h2))<1e-6:break
        h2=new
    rotated=varimax(loading)
    # Order factors according to theorized target dimensions T, L, C, not variance rank.
    absmeans=np.array([[np.mean(np.abs(rotated[i*4:(i+1)*4,j])) for j in range(k)] for i in range(3)])
    rows, cols=linear_sum_assignment(-absmeans)
    rotated=rotated[:,cols[np.argsort(rows)]]
    for j in range(k):
        if np.mean(rotated[j*4:(j+1)*4,j])<0:rotated[:,j]*=-1
    return rotated,np.sum(rotated**2,axis=1),np.linalg.eigvalsh(R)[::-1]

def parallel_analysis(n,p,seed=2026,reps=250):
    rng=np.random.default_rng(seed)
    vals=np.empty((reps,p))
    for r in range(reps):
        Z=rng.normal(size=(n,p))
        vals[r]=np.linalg.eigvalsh(np.corrcoef(Z,rowvar=False))[::-1]
    return np.quantile(vals,.95,axis=0)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default='pretest_120_SYNTHETIC.csv')
    ap.add_argument('--out',default='results_pretest')
    a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.input,encoding='utf-8-sig')
    missing=set(TEACHING)-set(df.columns)
    if missing:raise ValueError('Missing questionnaire item columns: '+','.join(sorted(missing)))
    x=df[TEACHING].apply(pd.to_numeric,errors='coerce')
    # Explicit complete-case handling, reproducible on any replacement input.
    invalid=~x.isin([1,2,3,4,5]).all(axis=1)
    clean=x.loc[~invalid].astype(float)
    if len(clean)<50:raise ValueError('Too few complete, valid 1-5 responses for a 12-item EFA')
    item_rows=[]
    for dimension,codes in GROUPS.items():
        sums=clean[codes].sum(axis=1)
        n_ext=int(np.floor(len(clean)*.27))
        order=np.argsort(sums.to_numpy(),kind='stable')
        lo=clean.iloc[order[:n_ext]];hi=clean.iloc[order[-n_ext:]]
        for col in codes:
            rr=stats.pearsonr(clean[col],(clean[codes].sum(axis=1)-clean[col]))
            t=stats.ttest_ind(hi[col],lo[col],equal_var=False)
            item_rows.append({'item':col,'factor':dimension,'n':len(clean),'n_low':n_ext,'n_high':n_ext,
                'mean':round(float(clean[col].mean()),4),'sd':round(float(clean[col].std()),4),
                'corrected_item_total_r':round(float(rr.statistic),4),
                'critical_ratio_t_welch':round(float(t.statistic),4),'extreme_group_p':float(t.pvalue)})
    ir=pd.DataFrame(item_rows)
    ir.to_csv(out/'item_analysis.csv',index=False,encoding='utf-8-sig')
    X=clean.to_numpy()
    kmo,chi,ddf,p=kmo_bartlett(X)
    L,comm,eigen=paf(X,k=3)
    loading_df=pd.DataFrame(L,columns=['Technical','Literacy','Creativity'])
    loading_df.insert(0,'item',TEACHING)
    loading_df['communality']=comm
    loading_df.to_csv(out/'paf_varimax_loadings.csv',index=False,encoding='utf-8-sig',float_format='%.5f')
    par=parallel_analysis(len(clean),len(TEACHING))
    pd.DataFrame({'rank':np.arange(1,13),'observed_eigenvalue':eigen,
                  'parallel_95pct_eigenvalue':par}).to_csv(out/'parallel_analysis.csv',index=False)
    rel={k:float(cronbach(clean[v])) for k,v in GROUPS.items()}
    report={'dataset_source':str(a.input),'n_input':len(df),'n_complete':len(clean),'n_excluded':int(invalid.sum()),
            'item_count':12,'extraction':'Principal axis factoring (PAF), Pearson matrix',
            'rotation':'Orthogonal varimax','factors_forced':3,'parallel_analysis_repetitions':250,
            'parallel_factors_95percent':int(sum(eigen>par)),
            'kmo_total':kmo,'bartlett_chi_square':chi,'bartlett_df':ddf,'bartlett_p':p,
            'cronbach_alpha_by_scale':rel,'variance_total_from_rotated_loadings':float(np.sum(L*L)/12),
            'warning':'Synthetic examples cannot reproduce the manuscript Tables 4-5; PAF/Varimax may not match the unspecified original EFA method.'}
    (out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
