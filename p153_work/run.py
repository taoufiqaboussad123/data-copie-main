"""Matched constant-feature ablation of equipment, frozen experimental controls."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,time,json
R=Path(__file__).resolve().parents[1];D=R/'p153_work'
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
r=load('p135',R/'p135_work/run.py');p=load('p116',R/'p116_work/run.py');u=load('p148',R/'p148_work/run.py');project=u.project
import response_cal as cal
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
def raw(t,q,drop):
    clean=lambda x:x.drop(columns=['id','seller_id','discount','n_messages'],errors='ignore')
    A,B,cat=r.designs(clean(t),clean(q));n=len([c for c in t if c.startswith('opt_')]);assert n==16
    # p135 design indices: 21 equipment count, followed by 16 equipment flags.
    assert np.array_equal(A[:,21],t.filter(regex='^opt_').sum(1).to_numpy())
    assert np.array_equal(A[:,22:22+n],t.filter(regex='^opt_').to_numpy())
    if drop:A[:,21:22+n]=0;B[:,21:22+n]=0
    X=r.expand(A,r.CUT);Z=r.expand(B,r.CUT);y=t.discount.to_numpy()
    w=np.broadcast_to(np.sqrt(np.r_[np.diff(r.CUT),1.])[None,:],(len(A),len(r.CUT))).ravel()
    m=HistGradientBoostingClassifier(max_iter=125,max_leaf_nodes=15,max_depth=5,min_samples_leaf=100,learning_rate=.07,l2_regularization=12,categorical_features=cat,monotonic_cst=[0]*A.shape[1]+[1],early_stopping=False,random_state=135)
    m.fit(X,(y[:,None]<=r.CUT[None,:]+1e-10).ravel(),sample_weight=w)
    F=m.predict_proba(Z)[:,1].reshape(len(B),len(r.CUT));F[:,-1]=1.;r.valid(F)
    return r.interp(F,r.CUT,cal.GRID)
def job(f):
    t0=time.time();it,iv,zi,zq,ext=cal.read_archive(f);d=r.core.d;t,q=d.iloc[it],d.iloc[iv]
    assert not set(t.seller_id)&set(q.seller_id)
    def read(path,key):
        with np.load(R/path) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
            return z[key].astype(float)
    P116=read(f'p116_work/cdf_{f}.npz','F');P133=read(f'p133_work/cdf_{f}.npz','regime_cdf');C=read(f'p106_work/group_cdf_{f}.npz','pool_control');P135=read(f'p135_work/cdf_{f}.npz','raw')
    A,B=cal.contextual(t,q,zi,zq);F=cal.grid_fast(*cal.knots(zi,ext['levels']),p.CUT);G=ext['F_raw']
    M=u.fit(A,B,F,G,t.discount.to_numpy());N=raw(t,q,False)
    delta=[float(np.max(abs(M-P116))),float(np.max(abs(N-P135)))]
    (D/f'parity_{f}.json').write_text(json.dumps({'P116':delta[0],'P135':delta[1]},indent=2))
    assert max(delta)<1e-6,delta
    # P116 contextual column order: intercept then 18th original context = option count.
    A[:,18]=0;B[:,18]=0
    H=u.fit(A,B,F,G,t.discount.to_numpy());J=raw(t,q,True)
    T=project(np.clip(P133+H-P116,0,1),cal.GRID)
    cdfs=dict(raw_control=N,raw_noopt=J,raw_control_pool=.5*(N+C),raw_noopt_pool=.5*(J+C),raw_control_mix=.375*P133+.375*C+.25*N,raw_noopt_mix=.375*P133+.375*C+.25*J,meta_noopt_pool=.5*(H+C),meta_noopt_transfer=.5*(T+C),meta_noopt_half=.25*(T+P133)+.5*C)
    out=pd.read_csv(R/f'p133_work/group_{f}.csv');assert np.array_equal(out.idx,iv) and np.array_equal(out.id,q.id) and np.allclose(out.y,q.discount)
    for k,V in cdfs.items():out[k]=cal.median(V)
    out.to_csv(D/f'group_{f}.csv',index=False)
    np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,**{k:v.astype('float32') for k,v in cdfs.items()})
    print(f,round(time.time()-t0,1),delta,{k:float(abs(out.y-out[k]).mean()) for k in ['adaptive_regime_pool','nonlinear_pool',*cdfs]},flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:list(ex.map(job,[1,3]))
