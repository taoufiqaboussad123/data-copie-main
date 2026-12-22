"""Value of observed odometer on genuinely known validation examples."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import importlib.util,sys,json,time
R=Path(__file__).resolve().parents[1];D=R/'p144_work';O=R/'deliverables/P144'
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
p=load('p141_core',R/'p141_work/run.py');core=p.core;cal=p.cal;nn=p.nn
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;t=d.iloc[it];q=d.iloc[iv];assert not set(t.seller_id)&set(q.seller_id)
    j=np.flatnonzero((q.km.notna()&q.price_firm.eq(0)).to_numpy());q=q.iloc[j];known=t.km.notna().to_numpy()
    A,B,cat=p.features(t,q);a,b=p.masked_features(A),p.masked_features(B);y=t.discount.to_numpy()
    age=2019-t.reg_year.to_numpy(float);aq=2019-q.reg_year.to_numpy(float)
    annual=t.km.to_numpy(float)/np.maximum(age,1)
    m=p.ordmodel(a[known],cat,annual[known],p.KCUT,seed=142,iters=110);P=p.pred(m,b,p.KCUT)
    km=np.minimum(315000.,p.mileage_quantiles(P,p.TAU)*np.maximum(aq[:,None],1));quant=np.minimum(315000.,p.mileage_quantiles(P,np.array([.1,.5,.9]))*np.maximum(aq[:,None],1))
    h=p.ordmodel(A[known],cat,y[known],p.CUT)
    Fobs=p.pred(h,B,p.CUT)
    Fpoint=p.pred(h,p.impute_features(B,quant[:,1],aq),p.CUT)
    F=p.pred(h,p.impute_features(np.repeat(B,len(p.TAU),axis=0),km.ravel(),np.repeat(aq,len(p.TAU))),p.CUT).reshape(len(q),len(p.TAU),len(p.CUT))
    Fm=F.mean(1);h0=p.ordmodel(a[known],cat,y[known],p.CUT);F0=p.pred(h0,b,p.CUT)
    lr=HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=13,min_samples_leaf=25,l2_regularization=10,learning_rate=.06,categorical_features=cat,early_stopping=False,random_state=144).fit(a,~known)
    propensity=lr.predict_proba(b)[:,1]
    # High propensity top quartile within heldout known flex, purely covariates.
    high=propensity>=np.quantile(propensity,.75)
    # Simple age-bin odometer control from reference known, without target.
    edges=[0,3,6,9,12,15,20,100];k=np.digitize(age,edges);l=np.digitize(aq,edges)
    med=np.array([np.median(t.km.to_numpy()[known&(k==v)]) if (known&(k==v)).sum()>=10 else np.median(t.km.to_numpy()[known]) for v in l])
    o=pd.DataFrame(dict(idx=iv[j],id=q.id.to_numpy(),fold=f,seller_id=q.seller_id.to_numpy(),y=q.discount.to_numpy(),km=q.km.to_numpy(),propensity=propensity,high_propensity=high,km_low=quant[:,0],km_median=quant[:,1],km_high=quant[:,2],km_age_median=med))
    for label,F in [('actual_km',Fobs),('posterior_point',Fpoint),('posterior_marginal',Fm),('no_km',F0)]:o[label]=cal.median(nn.interp(F,p.CUT,cal.GRID))
    o.to_csv(D/f'group_{f}.csv',index=False);print(f,len(o),{k:float(abs(o.y-o[k]).mean()) for k in ['actual_km','posterior_point','posterior_marginal','no_km']},flush=True)
    return o
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:o=pd.concat(list(ex.map(job,[1,3])),ignore_index=True)
    assert o.idx.is_unique;o.to_csv(O/'P144_OOF.csv',index=False);rows=[]
    for name,z in [('all',o),('high_propensity',o[o.high_propensity]),('other',o[~o.high_propensity]),*[(str(k),v) for k,v in o.groupby('fold')]]:
        for c in ['posterior_point','posterior_marginal','no_km']:
            g=abs(z.y-z[c])-abs(z.y-z.actual_km);lo,hi=core.ci(z,g)
            rows.append(dict(scope=name,n=len(z),control=c,control_mae=abs(z.y-z[c]).mean(),actual_km_mae=abs(z.y-z.actual_km).mean(),gain_actual_km=g.mean(),ci_lo=lo,ci_hi=hi,km_mae=abs(z.km-z.km_median).mean(),km_age_control_mae=abs(z.km-z.km_age_median).mean(),interval_80_coverage=np.mean((z.km>=z.km_low)&(z.km<=z.km_high))))
    a=pd.DataFrame(rows);a.to_csv(O/'P144_RESULTS.csv',index=False);print(a.to_string(index=False))
