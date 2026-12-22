import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,glob,hashlib
from pathlib import Path
import pandas as pd,numpy as np
sys.path.insert(0,'deliverables/P95');from p92_advanced_spatial_hurdle import bootstrap
D=pd.read_csv('artifacts/data/train.csv')
def load(pat):
    a=pd.concat([pd.read_csv(q).assign(seed=int(q.split('/')[-1].split('_')[1])) for q in glob.glob(pat)])
    assert len(a)==10000 and len(a[['seed','idx']].drop_duplicates())==10000
    return a
a=load('p95_work/oof_844*.csv');b=load('p95_work/aligned_844*.csv');c=load('p95_work/tail_844*.csv');e=load('p95_work/anchor_844*.csv')
for q in [b,c,e]:
    a=a.merge(q.drop(columns=[k for k in ['fold','y','P94','T4'] if k in q]),on=['idx','seed'],validate='one_to_one')
a=a.sort_values(['seed','idx']).reset_index(drop=True);assert np.array_equal(a.y.to_numpy(),np.tile(D.discount.to_numpy(),2))
p=a.P94; y=a.y; m=D.km.iloc[a.idx].isna().to_numpy();positive=(~m)&(p>.3)
a['P95_missing_only']=np.where(m,.6*p+.4*a['log_3.0'],p)
a['P95_T4_anchor']=np.where(m,.6*p+.4*a['log_3.0'],np.where(positive,.75*p+.25*a['ord_shift1.0'],p))
a['P95']=np.where(m,.6*p+.4*a['log_3.0'],np.where(positive,.6*p+.4*a['blend1.0'],p))
a['P95_50']=np.where(m,.5*p+.5*a['log_3.0'],np.where(positive,.6*p+.4*a['blend1.0'],p))
a['id']=D.id.iloc[a.idx].to_numpy()
rows=[];ff=[];cols=[k for k in a if k not in ['idx','seed','fold','y','id']]
for k in cols:
    g=abs(y-p)-abs(y-a[k])
    for seed in ['pooled',84471613,84471614]:
        ix=np.ones(len(a),bool) if seed=='pooled' else a.seed.eq(seed).to_numpy()
        z=pd.DataFrame(dict(idx=a.idx[ix],g=g[ix])).groupby('idx').g.mean()
        # Bootstrap pairs by seller, pooled on repeated labels before resampling.
        lo,hi=bootstrap(z.to_numpy(),D.seller_id.to_numpy())
        rows.append(dict(model=k,seed=seed,mae=float(abs(y[ix]-a.loc[ix,k]).mean()),gain_vs_P94=float(g[ix].mean()),lo=float(lo),hi=float(hi),wins=int((g[ix].groupby([a.seed[ix],a.fold[ix]]).mean()>0).sum())))
    for (seed,f),t in a.groupby(['seed','fold']):ff.append(dict(seed=seed,fold=f,model=k,mae=float(abs(t.y-t[k]).mean()),gain_vs_P94=float((abs(t.y-t.P94)-abs(t.y-t[k])).mean())))
r=pd.DataFrame(rows);r.to_csv('deliverables/P95_RESULTS.csv',index=False)
pd.DataFrame(ff).to_csv('deliverables/P95/P95_fold_results.csv',index=False)
for seed,t in a.groupby('seed'):
    t[['idx','id','fold','y','T4','P94','P95','log_3.0','blend1.0']].to_csv(f'deliverables/P95/oof_{seed}.csv',index=False)
g=abs(y-p)-abs(y-a.P95);neg=D.price_firm.iloc[a.idx].eq(0).to_numpy();old=D.reg_year.iloc[a.idx].le(2011).to_numpy()
segs={'km_absent':m,'km_present':~m,'km_present_P94_positive':positive,'km_present_P94_low':(~m)&(~positive),'ancien_negociable_sans_km':m&neg&old,'recent_negociable_sans_km':m&neg&~old,'ferme_sans_km':m&~neg,'negociable':neg,'ferme':~neg,'zero':y==0,'atom03':y==.3,'tail':y>.3}
sr=[]
for k,ix in segs.items():
    sr.append(dict(segment=k,n_avg=ix.sum()/2,mae_P94=float(abs(y[ix]-p[ix]).mean()),mae_P95=float(abs(y[ix]-a.P95[ix]).mean()),gain=float(g[ix].mean())))
pd.DataFrame(sr).to_csv('deliverables/P95/P95_segments.csv',index=False)
print(r.query("model in ['T4','P94','compact_800','compact_4000','base','param0','log_3.0','blend1.0','P95_missing_only','P95_T4_anchor','P95','P95_50']").round(6).to_string(index=False));print(pd.DataFrame(sr).round(6).to_string(index=False))
pooled=a.groupby('idx')[['y','T4','P94','P95']].mean();print('averaged predictions',pooled.drop(columns='y').sub(pooled.y,axis=0).abs().mean().to_dict())
p=Path('deliverables/P95_candidate_not_submitted.csv');s=pd.read_csv(p);q=pd.read_csv('artifacts/data/sample_submission.csv')
assert s.id.equals(q.id) and s.id.is_unique and len(s)==3000 and list(s)==['id','discount'] and np.isfinite(s.discount).all() and s.discount.between(0,100).all()
print('P95 candidate SHA-256',hashlib.sha256(p.read_bytes()).hexdigest())
print('candidate range',s.discount.min(),s.discount.max())
