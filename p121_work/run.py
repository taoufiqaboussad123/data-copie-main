"""P121: response-space ordinal learner with P99 historical rich covariates
and genuine crossfit P110 raw ranks. No P98/P104 query prediction is a
training feature. Historical cached supervised features are not fully nested.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
p118=load('p118_core',R/'p118_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
core=p118.core;h=p118.h
import numpy as np,pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
D=R/'p121_work';O=R/'deliverables/P121'
def expand(A,F,t,p):
    n,k=F.shape
    rel=(t[None,:]-p[:,None])/(1.+np.maximum(0,p[:,None]))
    return np.c_[np.repeat(A,k,axis=0),logit(np.clip(F.ravel(),.0001,.9999)),np.tile(np.log1p(t),n),rel.ravel()].astype('float32')
def job(s):
    f=1;d=core.d;it,iv,C,p,V,pv,M,Mq,T4=h.cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=h.get_transfer(s,f,it,iv);G,Gq=h.get_geo(s,f,it,iv);H,Hq=h.get_hed(s,f,it,iv)
    E,Eq=h.compact(H,M),h.compact(Hq,Mq)
    k=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    X=np.c_[C,M,N[:,k],G,E];A=np.c_[V,Mq,Nq[:,k],Gq,Eq]
    zi,zq,levels=core.read_p110(s,it,iv)
    W,Z=cal.contextual(tr,q,zi,zq);X=np.c_[X,W[:,1:]];A=np.c_[A,Z[:,1:]]
    with np.load(R/f'p112_work/import/p110_hist_{s}_1/fresh_cdf.npz') as z:ext={k:z[k] for k in z.files}
    assert np.array_equal(ext['it'],it) and np.array_equal(ext['iv'],iv)
    v,u=cal.knots(zi,levels);Ft=cal.grid_fast(v,u,cal.CUT);y=tr.discount.to_numpy()
    Y=(y[:,None]<=cal.CUT[None,:]+1e-10)
    w=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((Ft-.5)/.28)**2));w=(w/w.mean()).ravel()
    model=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*X.shape[1]+[1,1,1],early_stopping=False,random_state=116)
    model.fit(expand(X,Ft,cal.CUT,p),Y.ravel(),sample_weight=w)
    F=np.concatenate([model.predict_proba(expand(a,b,cal.GRID,c))[:,1].reshape(len(a),len(cal.GRID)) for a,b,c in zip(np.array_split(A,16),np.array_split(ext['F_raw'],16),np.array_split(pv,16))])
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-8).all();F[:,-1]=1.
    pred=cal.median(F)
    a=pd.read_csv(R/f'p118_work/pilot_{s}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['P121']=pred
    m=p118.masks(q)
    a['P99_P121']=np.maximum(0,a.P99+.35*m['except_private_flex_missing']*(pred-a.expert))
    a['P104T_P121_frozen']=np.maximum(0,a.P104T+(a.P99_P121-a.P99)*a.transfer)
    # Separate fixed direct 50% point pool; exploratory on the same historical pilots.
    a['P104T_P121_half']=.5*(a.P104T+pred)
    a.to_csv(D/f'pilot_{s}.csv',index=False);np.savez_compressed(D/f'cdf_{s}.npz',it=it,iv=iv,grid=cal.GRID,F=F.astype('float32'))
    print(s,{k:float(abs(a.y-a[k]).mean()) for k in ['expert','P121','P99','P99_P121','P104T','P104T_P121_frozen','P104T_P121_half']},flush=True)
    return a
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:o=pd.concat(list(ex.map(job,core.SEEDS)),ignore_index=True)
    o.to_csv(O/'P121_OOF.csv',index=False);rows=[]
    for scope,z in [('pooled',o),*list(o.groupby('seed'))]:
        for k,c in [('P121','expert'),('P121','P104T'),('P99_P121','P99'),('P104T_P121_frozen','P104T'),('P104T_P121_half','P104T')]:
            g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),n_unique=z.idx.nunique(),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/'P121_RESULTS.csv',index=False);print(a.to_string(index=False),flush=True)
