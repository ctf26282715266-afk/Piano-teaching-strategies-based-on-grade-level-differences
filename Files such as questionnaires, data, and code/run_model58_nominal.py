#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
For each focal X (C, L, T), include the other TWO strategy scores as *competing
predictor covariates* in both equations (constant across all specifications):
    M = iM + aX Xc + sum(dj Dj) + sum(aj Xc Dj) + gamma*Z + eM
    Y = iY + cprime Xc + bMc + sum(gj Dj) + sum(bj Mc Dj) + theta*Z + eY
where Dj indicate nominal educational stage 2/3/4; Stage 1 is Primary.
Z = gender(1 male/0 female), years piano (continuous), practice hours
(continuous), competing strategy scores (both centered). The former 3
are removed together in the 'without controls' sensitivity specification,
while the competing two strategies remain adjusted in BOTH specifications.
All continuous scores centered once at the FULL analysis sample means,
and the SAME center constants are used for subgroup analyses and bootstrap.

Conditional a(w)=(a + aj), b(w)=(b + bj), indirect(w)=a(w)*b(w),
bootstrap stage differences indirect(w2)-indirect(w1). Since nominal W,
there is NO single linear index of moderated mediation.


"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import csv
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE_NAMES=['Primary','Junior high','Senior high','University']
FOCALS={'C':'Interest and creativity','L':'Musical literacy','T':'Technical proficiency'}
STRATEGY={f:[f'{f}{k}' for k in range(1,5)] for f in ('T','L','C')}
MEDIATOR=['CS1','CS2','CS3','AE1','AE2','AE3','AE4']
OUTCOME=['CP_CON1','CP_CON2','CP_CON3','CP_ATT1','CP_ATT2','CP_ATT3','CP_CRE1','CP_CRE2','CP_CRE3']
ON_SITE=['CP_ATT1','CP_ATT2','CP_ATT3']
CREATIVE=['CP_CRE1','CP_CRE2','CP_CRE3']
CLINAMES=['coef','se_OLS','t_OLS','p_OLS','ci_OLS_low','ci_OLS_high']

def validate_and_score(csv_path):
    d=pd.read_csv(csv_path,encoding='utf-8-sig')
    cols=['record_id','stage','gender','years_piano','practice_hours'] + sum(STRATEGY.values(),[]) + MEDIATOR + OUTCOME
    missing=[c for c in cols if c not in d.columns]
    if missing: raise ValueError(f'CSV缺少字段: {missing}')
    assert d.record_id.is_unique,'record_id contains duplicates'
    raw_n=len(d)
    for c in cols[1:]: d[c]=pd.to_numeric(d[c],errors='coerce')
    d=d.dropna(subset=cols).reset_index(drop=True)
    if len(d)<50: raise ValueError('有效完整记录过少，无法执行此模型')
    for name in ('stage','gender'):
        d[name]=d[name].astype(int)
    if set(d.stage.unique())!={1,2,3,4}:raise ValueError('stage应包含完整4组，编码1小学/2初中/3高中/4大学')
    if not set(d.gender.unique()).issubset({0,1}): raise ValueError('gender编码需为1男/0女')
    for c in sum(STRATEGY.values(),[])+MEDIATOR+OUTCOME:
        if ((d[c]<1)|(d[c]>5)|((d[c]%1)!=0)).any():raise ValueError(f'Likert题项越界：{c}')
    if ((d.years_piano<0)|(d.practice_hours<0)).any():raise ValueError('学习年限/练习时间不得负值')
    for f,cs in STRATEGY.items():d[f]=d[cs].mean(axis=1)
    d['M']=d[MEDIATOR].mean(axis=1)
    d['Y']=d[OUTCOME].mean(axis=1)
    d['Y_onsite']=d[ON_SITE].mean(axis=1)
    d['Y_creative']=d[CREATIVE].mean(axis=1)
    centers={c:float(d[c].mean()) for c in ['T','L','C','M','years_piano','practice_hours']}
    for c,v in centers.items():d[c+'_c']=d[c]-v
    return d,raw_n,centers

def design(d,focal,controls=True,include_gender=True):
    """Get fully documented design matrices, 0-based indexes and columns."""
    x=d[focal+'_c'].to_numpy(float)
    m=d.M_c.to_numpy(float)
    dj=np.column_stack([(d.stage.to_numpy()==v).astype(float) for v in (2,3,4)])
    other=[s for s in ('C','L','T') if s!=focal]
    cm=[np.ones(len(d)),x,*dj.T,*(x*D for D in dj.T)]
    nm=['(Intercept)',focal+'_c','D_junior','D_senior','D_university','XxD_junior','XxD_senior','XxD_university']
    cy=[np.ones(len(d)),x,m,*dj.T,*(m*D for D in dj.T)]
    ny=['(Intercept)',focal+'_c','M_c','D_junior','D_senior','D_university','MxD_junior','MxD_senior','MxD_university']
    for c in ((['gender'] if include_gender else [])+['years_piano_c','practice_hours_c'] if controls else [])+[f'{s}_c' for s in other]:
        cm.append(d[c].to_numpy(float)); nm.append(c)
        cy.append(d[c].to_numpy(float)); ny.append(c)
    return np.column_stack(cm), np.column_stack(cy), nm, ny

def ols(X,y,names):
    b,_,rank,_=np.linalg.lstsq(X,y,rcond=None)
    if rank<X.shape[1]:raise ValueError('设计矩阵列不满秩（可能有空学段或常数自变量）')
    n,p=X.shape; resid=y-X@b; df=n-p
    sigma2=float(resid@resid/df)
    vc=np.linalg.inv(X.T@X)*sigma2
    ses=np.sqrt(np.diag(vc));tt=b/ses
    pv=2*stats.t.sf(np.abs(tt),df);crit=stats.t.ppf(.975,df)
    ssr=float(resid@resid);sst=float(np.square(y-y.mean()).sum())
    r2=1-ssr/sst;adj=1-(1-r2)*(n-1)/df
    tab=pd.DataFrame({'term':names,'coef':b,'se_OLS':ses,'t_OLS':tt,'p_OLS':pv,
                      'ci_OLS_low':b-crit*ses,'ci_OLS_high':b+crit*ses})
    mod={'n':n,'predictors':p,'df_residual':df,'R2':r2,'adj_R2':adj,'RMSE':sigma2**.5}
    return b,vc,tab,mod

def lincombo(b,vc,idx,plus_idx=None,df=None):
    w=np.zeros(len(b));w[idx]=1
    if plus_idx is not None:w[plus_idx]=1
    est=float(w@b);se=float(np.sqrt(w@vc@w));t=est/se
    pval=float(2*stats.t.sf(abs(t),df))
    z=stats.t.ppf(.975,df)
    return {'estimate':est,'SE':se,'t':t,'p':pval,'OLS95_low':est-z*se,'OLS95_high':est+z*se}

def slopes(beta_a,beta_b):
    # Corresponding indices in *both* equations as constructed by design().
    a=np.array([beta_a[1],beta_a[1]+beta_a[5],beta_a[1]+beta_a[6],beta_a[1]+beta_a[7]])
    b=np.array([beta_b[2],beta_b[2]+beta_b[6],beta_b[2]+beta_b[7],beta_b[2]+beta_b[8]])
    return a,b,a*b

def pct(v):
    clean=np.asarray(v)[np.isfinite(v)]
    if len(clean)<50: return (np.nan,np.nan,np.nan)
    lo,hi=np.percentile(clean,[2.5,97.5]);return (float(np.std(clean,ddof=1)),float(lo),float(hi))

def decision(lo,hi):return '95%CI excludes 0' if (lo>0 or hi<0) else '95%CI includes 0'

def bootstrap(XM,XY,ym,ys,boots,rng):
    """Paired case bootstrap, resample rows and jointly fit a & all outcomes.
    ys is n × k matrix; allows main, on-site and creative responses together.
    """
    n=len(ym);k=ys.shape[1];ind=np.empty((boots,4,k));a_out=np.empty((boots,4));b_out=np.empty((boots,4,k))
    for r in range(boots):
        ids=rng.integers(0,n,n)
        ba=np.linalg.lstsq(XM[ids],ym[ids],rcond=None)[0]
        bs=np.linalg.lstsq(XY[ids],ys[ids],rcond=None)[0]
        aa=np.array([ba[1],ba[1]+ba[5],ba[1]+ba[6],ba[1]+ba[7]])
        bb=np.stack([bs[2],bs[2]+bs[6],bs[2]+bs[7],bs[2]+bs[8]])
        a_out[r]=aa; b_out[r]=bb; ind[r]=aa[:,None]*bb
    return ind,a_out,b_out

def f_interaction(b,vc,indices):
    z=b[indices];CV=vc[np.ix_(indices,indices)]
    F=float(z@np.linalg.solve(CV,z)/len(indices))
    return F

def compute_models(df,bootstrap_n,seed,without_controls=False,by_gender=None):
    if by_gender is not None:df=df[df.gender==by_gender].copy()
    if len(df)<50:raise ValueError('Subgroup too small')
    out={'coeff':[],'slopes':[],'model':[],'table_core':[],'indirect':[],'contrasts':[],
         'robust19':[],'interaction_tests':[]}
    for q,focal in enumerate(('C','L','T')):
        XM,XY,nm,ny=design(df,focal,controls=not without_controls,include_gender=by_gender is None)
        ba,va,ta,ma=ols(XM,df.M.to_numpy(),nm)
        target_names=['Y'] if (without_controls or by_gender is not None) else ['Y','Y_onsite','Y_creative']
        YMAT=df[target_names].to_numpy(float)
        yfits={}
        for yi,ykey in enumerate(target_names):
            bb,vb,tb,mb=ols(XY,YMAT[:,yi],ny)
            yfits[ykey]=(bb,vb,tb,mb)
        for eq,tab,met in [('M',ta,ma),('Y',yfits['Y'][2],yfits['Y'][3])]:
            for _,trow in tab.iterrows():
                out['coeff'].append({'focal':focal,'equation':eq,**trow.to_dict()})
            out['model'].append({'focal':focal,'equation':eq,**met})
        bb,vb,tb,mb=yfits['Y']; aa,bbb,ind=slopes(ba,bb)
        for eq,coef,vc,idx in [('M:a path',ba,va,[5,6,7]),('Y:b path',bb,vb,[6,7,8])]:
            F=f_interaction(coef,vc,idx)
            df2=(ma if eq.startswith('M') else mb)['df_residual']
            out['interaction_tests'].append({'focal':focal,'path':eq,'F_joint_3df':F,'df_num':3,'df_den':df2,'p':float(stats.f.sf(F,3,df2))})
        rng=np.random.default_rng(seed+1009*q+100000*(int(without_controls))+200000*(0 if by_gender is None else by_gender+1))
        bs_ind,bs_a,bs_b=bootstrap(XM,XY,df.M.to_numpy(float),YMAT,bootstrap_n,rng)
        for g in range(4):
            la=lincombo(ba,va,1,[None,5,6,7][g],ma['df_residual'])
            lb=lincombo(bb,vb,2,[None,6,7,8][g],mb['df_residual'])
            for path,s in [('X→M (a)',la),('M→Y (b)',lb)]:
                out['slopes'].append({'focal':focal,'stage':STAGE_NAMES[g],'path':path,**s})
            std,lo,hi=pct(bs_ind[:,g,0])
            out['indirect'].append({'focal':focal,'stage':STAGE_NAMES[g],'a':aa[g],'b':bbb[g],
                 'indirect':ind[g],'bootSE':std,'CI_low':lo,'CI_high':hi,'inference':decision(lo,hi)})
            for yidx,yname in enumerate(target_names):
                if yidx==0:continue
                abl,bl,ilin=slopes(ba,yfits[yname][0]);se,lower,upper=pct(bs_ind[:,g,yidx])
                out['robust19'].append({'focal':focal,'stage':STAGE_NAMES[g],'outcome':yname,
                    'indirect':ilin[g],'bootSE':se,'CI_low':lower,'CI_high':upper,'inference':decision(lower,upper)})
        # 6 pairwise contrasts, INCLUDING primary vs nonprimary and adjacent-stage comparisons.
        for i in range(4):
            for j in range(i+1,4):
                se,lo,hi=pct(bs_ind[:,j,0]-bs_ind[:,i,0])
                out['contrasts'].append({'focal':focal,'higher':STAGE_NAMES[j],'lower':STAGE_NAMES[i],
                    'contrast':STAGE_NAMES[j]+' - '+STAGE_NAMES[i],
                    'indirect_difference':ind[j]-ind[i],'bootSE':se,'CI_low':lo,'CI_high':hi,'inference':decision(lo,hi)})
        # c': stage-invariant by Model-58 design, not a total effect.
        cprime=lincombo(bb,vb,1,None,mb['df_residual'])
        stage_weights=np.array([(df.stage==s).sum()/len(df) for s in range(1,5)])
        weighted_ind=float(ind@stage_weights)
        se,lo,hi=pct(bs_ind[:,:,0]@stage_weights)
        out['table_core'].append({'focal':focal,'row_type':'cprime direct association','stage':'All stages',
                                  'estimate':cprime['estimate'],'SE':cprime['SE'],'CI_low':cprime['OLS95_low'],
                                  'CI_high':cprime['OLS95_high'],'method':'OLS 95% t CI'})
        out['table_core'].append({'focal':focal,'row_type':'sample-stage-weighted avg indirect','stage':'All stages',
                                  'estimate':weighted_ind,'SE':se,'CI_low':lo,'CI_high':hi,'method':'bootstrap percentile 95% CI'})
        for g in range(4):
            se,lo,hi=pct(bs_ind[:,g,0]);out['table_core'].append({'focal':focal,'row_type':'conditional indirect association',
                'stage':STAGE_NAMES[g],'estimate':ind[g],'SE':se,'CI_low':lo,'CI_high':hi,'method':'bootstrap percentile 95% CI'})
        for j in range(1,4):
            se,lo,hi=pct(bs_ind[:,j,0]-bs_ind[:,0,0])
            out['table_core'].append({'focal':focal,'row_type':'contrast to primary','stage':STAGE_NAMES[j]+' - Primary',
                'estimate':ind[j]-ind[0],'SE':se,'CI_low':lo,'CI_high':hi,'method':'bootstrap percentile 95% CI'})
    return {k:pd.DataFrame(v) for k,v in out.items()}

def formal_gender_contrast(d,bootstrap_n,seed):
    """Joint gender contrasts from independent within-gender case resampling.
    This formally tests female minus male, NOT CI overlap of subgroup effects.
    Same main demographic adjustments, except gender constant is excluded.
    """
    rows=[]
    male=d.loc[d.gender==1].copy()
    female=d.loc[d.gender==0].copy()
    for q,f in enumerate(('C','L','T')):
        xm,xy,_,_=design(male,f,controls=True,include_gender=False)
        mm=male.M.to_numpy(float);ym=male[['Y']].to_numpy(float)
        rng=np.random.default_rng(seed+80000+q)
        boot_m,_,_=bootstrap(xm,xy,mm,ym,bootstrap_n,rng)
        xf,yf,_,_=design(female,f,controls=True,include_gender=False)
        mf=female.M.to_numpy(float);yyf=female[['Y']].to_numpy(float)
        rng=np.random.default_rng(seed+90000+q)
        boot_f,_,_=bootstrap(xf,yf,mf,yyf,bootstrap_n,rng)
        for s,stage in enumerate(STAGE_NAMES):
            dif=boot_f[:,s,0]-boot_m[:,s,0]
            se,lo,hi=pct(dif)
            rows.append({'focal':f,'stage':stage,'bootSE_of_difference':se,
                'difference_CI_low':lo,'difference_CI_high':hi,
                'formal_gender_difference_test':decision(lo,hi),
                'bootstrap_reps':bootstrap_n})
    return pd.DataFrame(rows)

def export_csv(df,path):df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.9g')

def figures(indirect_df,contrasts_df,out):
    # A pure-data visual; no synthetic claim as observed measurements.
    fig,axs=plt.subplots(1,3,figsize=(13.2,3.9),sharey=True)
    for ax,(f,lab) in zip(axs,FOCALS.items()):
        d=indirect_df[indirect_df.focal==f].set_index('stage').loc[STAGE_NAMES]
        x=np.arange(4);y=d.indirect.to_numpy(float)
        low=d.CI_low.to_numpy(float);high=d.CI_high.to_numpy(float)
        ax.errorbar(x,y,yerr=np.vstack([y-low,high-y]),fmt='o-',capsize=4,lw=1.7)
        ax.axhline(0,lw=.8,alpha=.4)
        ax.set_xticks(x,labels=['Primary','Junior','Senior','Univ.'],rotation=25)
        ax.set_title(lab,fontsize=11);ax.set_ylim(-.35,.5)
    axs[0].set_ylabel('Conditional indirect association (b)')
    fig.suptitle('Four nominal educational stages — SYNTHETIC DEMONSTRATION',fontsize=12)
    fig.tight_layout();fig.savefig(out/'Figure3_conditional_indirect_SYNTHETIC.png',dpi=220,bbox_inches='tight')
    fig.savefig(out/'Figure3_conditional_indirect_SYNTHETIC.pdf',bbox_inches='tight')
    plt.close(fig)
    # Forest-style stage difference CI explicitly addresses reviewer #1.
    fig,axs=plt.subplots(1,3,figsize=(13.5,5.0),sharex=True)
    for ax,(f,lab) in zip(axs,FOCALS.items()):
        d=contrasts_df[contrasts_df.focal==f].iloc[::-1]
        z=np.arange(len(d)); yy=d.indirect_difference.to_numpy(float)
        ax.errorbar(yy,z,xerr=np.vstack([yy-d.CI_low.to_numpy(float),d.CI_high.to_numpy(float)-yy]),fmt='o',capsize=3)
        ax.axvline(0,lw=.8,alpha=.6);ax.set_yticks(z,labels=d.contrast.tolist(),fontsize=8)
        ax.set_title(lab,fontsize=11);ax.set_xlabel('Bootstrap difference (b)')
    fig.suptitle('Pairwise contrasts of conditional indirect effects — SYNTHETIC',fontsize=12)
    fig.tight_layout();fig.savefig(out/'Figure4_pairwise_contrasts_SYNTHETIC.png',dpi=220,bbox_inches='tight');plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description='Tables 15-21, nominal stage, 5000 case-bootstrap')
    ap.add_argument('--input',default='formal_423_SYNTHETIC.csv')
    ap.add_argument('--out',default='输出结果')
    ap.add_argument('--bootstrap',type=int,default=5000)
    ap.add_argument('--seed',type=int,default=20261019)
    args=ap.parse_args()
    if args.bootstrap<100:raise ValueError('For published results use >= 5000 bootstrap; >=100 for smoke test')
    start=time.time();output=Path(args.out);output.mkdir(parents=True,exist_ok=True)
    d,raw_n,means=validate_and_score(Path(args.input))
    data_sha256=hashlib.sha256(Path(args.input).read_bytes()).hexdigest()
    print('Input',args.input, 'raw n=',raw_n,'complete-case n=',len(d),'boot=',args.bootstrap,flush=True)
    print('Nominal stage counts',d.stage.value_counts().sort_index().to_dict(),flush=True)
    primary=compute_models(d,args.bootstrap,args.seed)
    print('Main/alternative Y finished',round(time.time()-start,1),'seconds',flush=True)
    nocov=compute_models(d,args.bootstrap,args.seed,without_controls=True)
    print('No-demographic-controls finished',round(time.time()-start,1),'seconds',flush=True)
    male=compute_models(d,args.bootstrap,args.seed,by_gender=1)
    female=compute_models(d,args.bootstrap,args.seed,by_gender=0)
    print('Gender subgroup finished',round(time.time()-start,1),'seconds',flush=True)
    # explicit table15: 12 a slopes and 12 b slopes, b can differ by focal model.
    for table,component in [('Table15_simple_slopes',primary['slopes']),
            ('Table16_Interest',primary['table_core'].query("focal=='C'")),
            ('Table17_Literacy',primary['table_core'].query("focal=='L'")),
            ('Table18_Technical',primary['table_core'].query("focal=='T'"))]:export_csv(component,output/(table+'.csv'))
    export_csv(primary['robust19'],output/'Table19_onsite_creative.csv')
    # Old table20 listed a single moderated-mediation INDEX: corrected table instead
    # compares the 4 conditional indirect effects and 3 stage-vs-primary contrasts.
    t20=[]
    for f in ('C','L','T'):
        for stage in STAGE_NAMES:
            s1=primary['indirect'].query('focal==@f and stage==@stage').iloc[0]
            s2=nocov['indirect'].query('focal==@f and stage==@stage').iloc[0]
            t20.append({'focal':f,'estimand':'conditional indirect','stage_or_contrast':stage,
                'with_controls':s1.indirect,'with_controls_CI_low':s1.CI_low,'with_controls_CI_high':s1.CI_high,
                'without_controls':s2.indirect,'without_controls_CI_low':s2.CI_low,
                'without_controls_CI_high':s2.CI_high,'difference_without_minus_with':s2.indirect-s1.indirect})
        for g in STAGE_NAMES[1:]:
            st=g+' - Primary'
            s1=primary['contrasts'].query('focal==@f and contrast==@st').iloc[0]
            s2=nocov['contrasts'].query('focal==@f and contrast==@st').iloc[0]
            t20.append({'focal':f,'estimand':'stage contrast vs primary','stage_or_contrast':st,
                'with_controls':s1.indirect_difference,'with_controls_CI_low':s1.CI_low,'with_controls_CI_high':s1.CI_high,
                'without_controls':s2.indirect_difference,'without_controls_CI_low':s2.CI_low,
                'without_controls_CI_high':s2.CI_high,'difference_without_minus_with':s2.indirect_difference-s1.indirect_difference})
    export_csv(pd.DataFrame(t20),output/'Table20_no_demographic_controls.csv')
    # Table21 male/female side by side. Subgroups not claimed statistically different;
    # pairwise gender contrasts are NOT inferred from separately overlapping CIs.
    t21=[]
    gender_diff=formal_gender_contrast(d,args.bootstrap,args.seed)
    for f in ('C','L','T'):
        for stage in STAGE_NAMES:
            a=male['indirect'].query('focal==@f and stage==@stage').iloc[0]
            b=female['indirect'].query('focal==@f and stage==@stage').iloc[0]
            t21.append({'focal':f,'stage':stage,'male_indirect':a.indirect,
               'male_ci_low':a.CI_low,'male_ci_high':a.CI_high,
               'female_indirect':b.indirect,'female_ci_low':b.CI_low,'female_ci_high':b.CI_high,
               'female_minus_male_point':b.indirect-a.indirect,
               'note':'Gender contrasts use an independent within-gender joint bootstrap'})
    t21=pd.DataFrame(t21).merge(gender_diff,on=['focal','stage'],how='left')
    export_csv(t21,output/'Table21_gender_subgroups.csv')
    for key,fname in [('coeff','A_all_regression_coefficients.csv'),('interaction_tests','B_interaction_joint_F_tests.csv'),
        ('model','C_OLS_model_diagnostics.csv'),('indirect','D_conditional_indirect_and_bootstrap.csv'),
        ('contrasts','E_all_six_pairwise_stage_contrasts.csv'),('slopes','F_all_conditional_slopes.csv')]:
        export_csv(primary[key],output/fname)
    figs=figures(primary['indirect'],primary['contrasts'],output)
    manifest={'data_warning':'Only a synthetic-example analysis if using supplied CSV. Not original empirical findings.',
        'analysis':'3 separate nominal-moderator two-equation Model-58-equivalent linear OLS models (C/L/T focal), competing strategies adjusted',
        'input':str(Path(args.input).resolve()),'data_sha256':data_sha256,'raw_n':raw_n,
        'complete_case_n':len(d),'omitted_incomplete':raw_n-len(d),
        'stage_codes':dict(enumerate(STAGE_NAMES,start=1)),'gender_codes':{'1':'Male','0':'Female'},
        'stage_counts':d.stage.value_counts().sort_index().to_dict(),
        'center_variables_at_full_sample_mean':means,'bootstrap':{'type':'ordinary case bootstrap, sample with replacement','repetitions':args.bootstrap,'seed':args.seed,
        'CI':'two-sided percentile at 2.5 and 97.5 percentiles','note':'not bias corrected; software-specific BC/BCa differs'},
        'inference':'Unstandardized OLS coefficients; simple-slope analytical SE/t via single regression covariance; indirect association only',
        'covariates_main':['gender','years_piano_c','practice_hours_c','other two centered strategy scores'],
        'covariates_without_controls':['other two centered strategy scores'],
        'clustering':'None: individual case bootstrap; teacher/school clusters unknown',
        'packages':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'scipy':__import__('scipy').__version__,
                    'matplotlib':matplotlib.__version__},'elapsed_sec':round(time.time()-start,1)}
    (output/'analysis_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Finished in',round(time.time()-start,1),'seconds; output',output,flush=True)

if __name__=='__main__':main()
