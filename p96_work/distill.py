"""P96 transductive teacher matching using ONLY heldout T4 predictions, not heldout labels.
It is not exact T4 OOF and is evaluated only against external labels after fitting.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P95'));sys.path.insert(0,str(ROOT/'p95_work'))
from aligned import matrices_for
from p95_core import *
from calibration import design,param_cdf,ordinal_cdf
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from tail_specialist import fit_distribution
from scipy.special import expit

def distill(C,p,D,pv,T4,g):
    # Cross-fitted teacher mapping diagnostics on target-free query batch, fit final map on full batch.
    # Ridge/HGB fit on T4 teacher labels only. Training references were NEVER given historical query labels.
    def fit(a,b,pa,pb,y):
        aa,bb=design(a,b);z=np.log1p(y)-np.log1p(pa)
        w=Ridge(alpha=35,fit_intercept=False).fit(aa,z)
        v1=np.expm1(np.log1p(pb)+w.predict(bb))
        m=HistGradientBoostingRegressor(loss='squared_error',max_iter=90,max_leaf_nodes=7,min_samples_leaf=35,
                   l2_regularization=10,learning_rate=.05,random_state=96).fit(a,z)
        v2=np.expm1(np.log1p(pb)+m.predict(b))
        return np.clip(.5*(v1+v2),0,45)
    p_hat=fit(D,C,pv,p,T4)
    q_hat=np.zeros(len(T4))
    for a,b in GroupKFold(5).split(T4,groups=g):
        q_hat[b]=fit(D[a],D[b],pv[a],pv[b],T4[a])
    return p_hat,q_hat

def shift(C,p,pa):
    d=C.copy();d[:,:3]=np.maximum(0,d[:,:3]+(pa-p)[:,None]);return d
def train_ord(C,y,p):
    r=len(CUTS)
    def xx(a,p):
        c=np.tile(CUTS,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    m=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=19,min_samples_leaf=90,l2_regularization=15,
         learning_rate=.055,monotonic_cst=[0]*C.shape[1]+[1]*4,random_state=96).fit(xx(C,p),(y[:,None]<=CUTS).ravel())
    def predict(D,pv):
        F=np.maximum.accumulate(m.predict_proba(xx(D,pv))[:,1].reshape(len(D),r),axis=1)
        return np.array([np.interp(GRID,CUTS,f) for f in F])
    return predict

def pred(C,y,p,D,pv,T4,p94,g,full=True):
    p_hat,q_hat=distill(C,p,D,pv,T4,g)
    results={'teacher_hat':q_hat}
    # Half and full matching limit the risk due to indirect dependence of pseudo-labels on reference y.
    for w in [.5,1.]:
        pcal=(1-w)*p+w*p_hat;ca=shift(C,p,pcal)
        model=train_ord(ca,y,pcal)
        for name,qanchor in [('T4',T4),('P94',p94),('blend',.5*(p94+T4)),('pred',q_hat)]:
            da=shift(D,pv,qanchor)
            results[f'ord{w}_{name}']=median(model(da,qanchor))
        if full:
            da=shift(D,pv,.5*(p94+T4));pa=.5*(p94+T4)
            results[f'tail{w}']=median(fit_distribution(ca,y,pcal,da,pa,'log',weight=3.))
            # Reference tail entirely teacher-distilled, but query moves only halfway to T4.
            pa=.5*(pv+T4);da=shift(D,pv,pa)
            results[f'tailhalf{w}']=median(fit_distribution(ca,y,pcal,da,pa,'log',weight=3.))
    return results

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    t,iv,A,C,p,B,D,pv,y,T4=matrices_for(s,f,d)
    ref=pd.read_csv(ROOT/f'deliverables/P95/oof_{s}.csv').set_index('idx').loc[iv]
    assert np.array_equal(ref.id,d.id.iloc[iv]);assert np.array_equal(ref.y,d.discount.iloc[iv])
    out=pred(C,y,p,D,pv,T4,ref.P94.to_numpy(),d.seller_id.iloc[iv].to_numpy())
    yv=d.discount.iloc[iv].to_numpy()
    df=pd.DataFrame(dict(idx=iv,y=yv,fold=f,T4=T4,P94=ref.P94.to_numpy(),P95=ref.P95.to_numpy(),**out))
    df.to_csv(ROOT/f'p96_work/distill_{s}_{f}.csv',index=False)
    print(s,f,'teacher error',np.abs(T4-out['teacher_hat']).mean(),' '.join(f'{k}:{abs(yv-v).mean():.5f}' for k,v in out.items() if k!='teacher_hat'),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
