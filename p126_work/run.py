"""Native categorical and technical calibration of genuine crossfit raw CDF."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
D=R/'p126_work';O=R/'deliverables/P126'
def catcols(d):
    out=d[['make','model','version','gearbox','fuel','body_type','color','origin','city','service_history']].fillna('NA').astype(str).copy()
    out['model']=(out['make']+'|'+out['model'])
    out['version']=out['model']+'|'+out['version'].str.lower().str.strip()
    return out
def cats(t,q):
    a,b=catcols(t),catcols(q);x=[];z=[]
    for c in a:
        count=a[c].value_counts()
        levels=count[count>=8].iloc[:100].index
        lookup={k:j+1 for j,k in enumerate(levels)}
        x.append(a[c].map(lookup).fillna(0).to_numpy(float));z.append(b[c].map(lookup).fillna(0).to_numpy(float))
    return np.column_stack(x),np.column_stack(z)
def tech(t):
    eng=np.where(t.engine_l>10,t.engine_l/1000,t.engine_l)
    return np.c_[eng,t.fiscal_power,t.seats,t.doors,t.post_month,t.ad_weekday,np.sin(2*np.pi*t.ad_hour/24),np.cos(2*np.pi*t.ad_hour/24),t.filter(regex='^opt_').to_numpy(float)]
def fit(A,B,F,Fq,Y,w,catmask):
    X=cal.expand(A,F,cal.CUT)
    m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],categorical_features=catmask,early_stopping=False,random_state=116)
    m.fit(X,Y.ravel(),sample_weight=w)
    C=np.concatenate([m.predict_proba(cal.expand(a,b,cal.GRID))[:,1].reshape(len(a),len(cal.GRID)) for a,b in zip(np.array_split(B,16),np.array_split(Fq,16))])
    assert np.isfinite(C).all() and (np.diff(C,axis=1)>=-1e-8).all();C[:,-1]=1.
    return C
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    A,B=cal.contextual(tr,q,zi,zq);x,z=cats(tr,q)
    v,u=cal.knots(zi,ext['levels']);F=cal.grid_fast(v,u,cal.CUT)
    Y=(tr.discount.to_numpy()[:,None]<=cal.CUT[None,:]+1e-10)
    w=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((F-.5)/.28)**2));w=(w/w.mean()).ravel()
    a=np.c_[A,x];b=np.c_[B,z]
    # expand drops the first intercept column, appends ordinal features.
    cm=[False]*(A.shape[1]-1)+[True]*x.shape[1]+[False]*2
    F0=fit(a,b,F,ext['F_raw'],Y,w,cm)
    u,v=tech(tr),tech(q);a=np.c_[A,x,u];b=np.c_[B,z,v]
    cm=[False]*(A.shape[1]-1)+[True]*x.shape[1]+[False]*(u.shape[1]+2)
    F1=fit(a,b,F,ext['F_raw'],Y,w,cm)
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F106=z['pool_control'].astype(float)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['categorical']=cal.median(F0);a['categorical_tech']=cal.median(F1)
    a['categorical_pool']=cal.median(.5*(F0+F106));a['categorical_tech_pool']=cal.median(.5*(F1+F106))
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,F0=F0.astype('float32'),F=F1.astype('float32'))
    print(f,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear','nonlinear_pool','categorical','categorical_tech','categorical_pool','categorical_tech_pool']},flush=True)
    return a
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
