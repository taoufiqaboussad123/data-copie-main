import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'p111_work'))
import response_cal as cal
import numpy as np,pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import isotonic_regression
from concurrent.futures import ProcessPoolExecutor
D=R/'p147_work'
CUT=np.array([0.,.3,1.,2.,3.,4.,5.,6.,7.5,9.,10.,12.5,15.,18.,22.,30.,45.])
def project(Z,grid):
    W=np.r_[np.diff(grid),1.]
    z=np.vstack([isotonic_regression(row,sample_weight=W,y_min=0,y_max=1) for row in Z])
    z[:,-1]=1.
    assert np.isfinite(z).all() and (np.diff(z,axis=1)>=-1e-8).all()
    return z
def run(f):
    it,iv,zi,zq,ext=cal.read_archive(f)
    data=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    tr,q=data.iloc[it],data.iloc[iv]
    assert not set(tr.seller_id)&set(q.seller_id)
    A,B=cal.contextual(tr,q,zi,zq)
    P=cal.grid_fast(*cal.knots(zi,ext['levels']),CUT)
    Q=cal.grid_fast(*cal.knots(zq,ext['levels']),CUT)
    y=tr.discount.to_numpy()
    F=np.ones_like(Q)
    for j,t in enumerate(CUT[:-1]):
        a=np.c_[A[:,1:],logit(np.clip(P[:,j],.0001,.9999))]
        b=np.c_[B[:,1:],logit(np.clip(Q[:,j],.0001,.9999))]
        k=(y<=t+1e-10).astype(int)
        w=.3+np.exp(-((P[:,j]-.5)/.28)**2)
        if np.unique(k).size==1 or np.bincount(k,minlength=2).min()<25:
            F[:,j]=Q[:,j]
            continue
        m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=11,max_depth=4,min_samples_leaf=35,learning_rate=.05,l2_regularization=12,monotonic_cst=[0]*(a.shape[1]-1)+[1],early_stopping=False,random_state=147)
        m.fit(a,k,sample_weight=w/w.mean());F[:,j]=m.predict_proba(b)[:,1]
    Z=project(F,CUT)
    H=np.vstack([np.interp(cal.GRID,CUT,row) for row in Z])
    def read(path,key):
        with np.load(R/path) as a:
            assert np.array_equal(a['it'],it) and np.array_equal(a['iv'],iv)
            return a[key].astype(float)
    P116=read(f'p116_work/cdf_{f}.npz','F')
    P133=read(f'p133_work/cdf_{f}.npz','regime_cdf')
    C=read(f'p106_work/group_cdf_{f}.npz','pool_control')
    taper=np.interp(cal.GRID,[0,2,5,15,22,45],[0,0,1,1,0,0])
    # Match only targeted band correction; preserve P133 field.
    M=project(np.clip(P133+taper[None,:]*(H-P116),0,1),cal.GRID)
    out=pd.read_csv(R/f'p133_work/group_{f}.csv')
    assert np.array_equal(out.idx,iv) and np.array_equal(out.id,q.id) and np.allclose(out.y,q.discount)
    cdfs={'specialist_pool':.5*(H+C),'specialist_blend':.25*(H+P133)+.5*C,'middle_band':.5*(M+C)}
    for k,v in cdfs.items():out[k]=cal.median(v)
    out.to_csv(D/f'group_{f}.csv',index=False)
    np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,cuts=CUT,grid=cal.GRID,raw=F.astype('float32'),projected=Z.astype('float32'),**{k:v.astype('float32') for k,v in cdfs.items()})
    print(f,{k:float(abs(out.y-out[k]).mean()) for k in ['nonlinear_pool','adaptive_regime_pool',*cdfs]},flush=True)
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(run,fs))
