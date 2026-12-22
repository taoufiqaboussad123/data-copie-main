"""P120: factorization by actual point masses (0, .3, continuous tail).
Fixed nested P110 inner raw CDF, same outer groups and pool as P116.
No labels from held-out query used by any training step.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
core=load('p114_core',R/'p114_work/run.py')
cal=load('p116_core',R/'p116_work/run.py')
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
D=R/'p120_work';O=R/'deliverables/P120'
def mass(z):
    return z['p0']+(1-z['p0'])*z['pm']
def conditional(F,L):
    return np.clip((F-L[:,None])/np.maximum(1.-L[:,None],1e-9),0,1)
def fitgate(A,B,y):
    mod=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=9,max_depth=3,min_samples_leaf=35,l2_regularization=12,learning_rate=.045,early_stopping=False,random_state=120)
    return mod.fit(A,y).predict_proba(B)[:,1]
def job(f):
    it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv]
    assert not set(tr.seller_id)&set(q.seller_id)
    A,B=cal.contextual(tr,q,zi,zq)
    y=tr.discount.to_numpy();pos=y>0;tail=y>.3
    p0=fitgate(A[:,1:],B[:,1:],y==0)
    pm=fitgate(A[pos,1:],B[:,1:],y[pos]<=.3)
    Lq=p0+(1-p0)*pm
    L=mass(zi);LL=mass(zq)
    v,u=cal.knots(zi,ext['levels']);cuts=cal.CUT[2:];Ft=conditional(cal.grid_fast(v,u,cuts),L)
    Y=(y[tail,None]<=cuts[None,:]+1e-10)
    target=np.clip((.5-L[tail])/np.maximum(1-L[tail],1e-9),.05,.5)
    W=np.r_[np.diff(cuts),2.][None,:]*(.30+np.exp(-((Ft[tail]-target[:,None])/.28)**2))
    X=cal.expand(A[tail],Ft[tail],cuts)
    m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=120,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],early_stopping=False,random_state=116)
    m.fit(X,Y.ravel(),sample_weight=(W/W.mean()).ravel())
    Ftq=conditional(ext['F_raw'][:,2:],LL)
    T=np.concatenate([m.predict_proba(cal.expand(a,b,cal.GRID[2:]))[:,1].reshape(len(a),len(cal.GRID)-2) for a,b in zip(np.array_split(B,16),np.array_split(Ftq,16))])
    F=np.c_[p0,Lq,Lq[:,None]+(1-Lq[:,None])*T];F[:,-1]=1.
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-8).all()
    with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F106=z['pool_control'].astype(float)
    with np.load(R/f'p116_work/cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F116=z['F'].astype(float)
    a=pd.read_csv(R/f'p116_work/group_{f}.csv');assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['factorized']=cal.median(F);a['factorized_pool']=cal.median(.5*(F106+F));a['factorized_diverse_pool']=cal.median(.5*F106+.25*F+.25*F116)
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,F=F.astype('float32'))
    print(f,{k:float(abs(a.y-a[k]).mean()) for k in ['nonlinear','nonlinear_pool','factorized','factorized_pool','factorized_diverse_pool']},flush=True)
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
