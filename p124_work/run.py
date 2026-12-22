"""Smooth multi-output CDF residual kernel, genuine P110 inner distributions."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
sys.path.insert(0,str(R/'p111_work'))
from response_cal import calibrate,apply
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
D=R/'p124_work';O=R/'deliverables/P124'
def grams(A,B,features=None):
    def rk(x,y,scale):
        return np.exp(-cdist(x,y,'sqeuclidean')/(scale*max(1,x.shape[1])))
    # Include regime, raw P110 shape and geo as separate structured kernels.
    a=A[:,1:26];b=B[:,1:26];g=A[:,26:];h=B[:,26:]
    ur=a[:,[5,6,3]];vr=b[:,[5,6,3]]
    def get(b,h,vr,market):
        main=rk(b,a,1.2);reg=rk(vr,ur,.55);geo=rk(h,g,.8)
        K=.40*main+.20*main*reg+.20*main*geo+.20*rk(b,a,4.)
        if market is not None:K=.65*K+.35*rk(market,features[0],1.5)*reg
        return K
    K=get(a,g,ur,None if features is None else features[0]);Q=get(b,h,vr,None if features is None else features[1])
    return K,Q
def fit(A,B,Y,ref,base,extra=None):
    K,Q=grams(A,B,extra);K.flat[::len(K)+1]+=5.
    residual=Y-ref
    coef=cho_solve(cho_factor(K,overwrite_a=True,check_finite=False),residual,check_finite=False)
    correction=Q@coef
    # Linear interpolation of residual, preserves both mass cut points.
    F=base+np.vstack([np.interp(cal.GRID,cal.CUT,x) for x in correction])
    w=np.r_[np.diff(cal.GRID),.1]
    iso=IsotonicRegression(increasing=True,y_min=0,y_max=1)
    F=np.vstack([iso.fit_transform(cal.GRID,np.clip(x,0,1),sample_weight=w) for x in F])
    F[:,-1]=1.
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-10).all()
    return F
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    A,B=cal.contextual(tr,q,zi,zq);y=tr.discount.to_numpy()
    a,b,meta=calibrate(A,np.r_[A,B],ext['pit_left'],ext['pit_right'])
    delta=max(np.max(abs(a[len(it):]-ext['a_context'])),np.max(abs(b[len(it):]-ext['b_context'])))
    assert delta<.025
    v,u=cal.knots(zi,ext['levels']);F=cal.grid_fast(v,u,cal.CUT)
    Fc=apply(F,a[:len(it)],b[:len(it)])
    base=apply(ext['F_raw'],ext['a_context'],ext['b_context'])
    Y=(y[:,None]<=cal.CUT[None,:]+1e-10).astype(float)
    with np.load(R/f'p123_work/features_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
        sc=StandardScaler().fit(z['A']);extra=(np.clip(sc.transform(z['A']),-4,4),np.clip(sc.transform(z['B']),-4,4))
    F0=fit(A,B,Y,Fc,base);F1=fit(A,B,Y,Fc,base,extra)
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F106=z['pool_control'].astype(float)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['kernel']=cal.median(F0);a['kernel_market']=cal.median(F1)
    a['kernel_pool']=cal.median(.5*(F0+F106));a['kernel_market_pool']=cal.median(.5*(F1+F106))
    priority=(q.price_firm.eq(0)&q.km.notna()).to_numpy();a['kernel_market_route']=np.where(priority,a.kernel_market_pool,a.nonlinear_pool);a['priority']=priority
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,F0=F0.astype('float32'),F=F1.astype('float32'))
    print(f,delta,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear','nonlinear_pool','kernel','kernel_market','kernel_pool','kernel_market_pool','kernel_market_route']},flush=True)
    return a
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
