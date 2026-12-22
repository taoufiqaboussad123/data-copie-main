import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'p111_work'))
from response_cal import read_archive,grid_fast,contextual,knots,GRID,median,np,pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
D=R/'p116_work';O=R/'deliverables/P116'
CUT=np.r_[0.,.3,np.arange(.5,20.01,.5),22.,25.,30.,36.,45.]
def expand(A,F,t):
    n,k=F.shape
    return np.c_[np.repeat(A[:,1:],k,axis=0),logit(np.clip(F.ravel(),.0001,.9999)),np.tile(np.log1p(t),n)].astype('float32')
def run(f):
    it,iv,zi,zq,ext=read_archive(f)
    d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');tr,q=d.iloc[it],d.iloc[iv]
    assert not set(tr.seller_id)&set(q.seller_id)
    A,B=contextual(tr,q,zi,zq)
    v,u=knots(zi,ext['levels']);Ft=grid_fast(v,u,CUT)
    y=tr.discount.to_numpy()
    Y=(y[:,None]<=CUT[None,:]+1e-10).astype(np.int8)
    widths=np.r_[np.diff(CUT),2.]
    w=widths[None,:]*(.30+np.exp(-((Ft-.5)/.28)**2));w=w.ravel();w=w/w.mean()
    X=expand(A,Ft,CUT)
    m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],early_stopping=False,random_state=116)
    m.fit(X,Y.ravel(),sample_weight=w)
    # Full grid in chunks; CDF end is necessarily 1 at the max support of 45.
    F=np.concatenate([m.predict_proba(expand(a,b,GRID))[:,1].reshape(len(a),len(GRID)) for a,b in zip(np.array_split(B,16),np.array_split(ext['F_raw'],16))])
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-8).all()
    F[:,-1]=1.
    with np.load(R/f'p106_work/group_cdf_{f}.npz',allow_pickle=False) as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
        F106=z['pool_control'].astype(float)
    a=pd.read_csv(R/f'p111_work/p110_import/p110_fresh_group{f}/oof.csv')
    assert np.array_equal(a.idx,iv) and np.array_equal(a.id,q.id) and np.allclose(a.y,q.discount)
    a['nonlinear']=median(F);a['nonlinear_pool']=median(.5*(F+F106));a['seller_id']=q.seller_id.to_numpy()
    a.to_csv(D/f'group_{f}.csv',index=False);np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=GRID,F=F.astype('float32'))
    print(f,{k:float(abs(a.y-a[k]).mean()) for k in ['fresh_context','fresh_context_P106_pool','nonlinear','nonlinear_pool']},flush=True)
if __name__=='__main__':
    folds=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(folds))) as ex:list(ex.map(run,folds))
