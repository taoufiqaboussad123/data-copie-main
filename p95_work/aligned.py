import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p95_work'))
from surrogate import *
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from calibration import param_cdf,ordinal_cdf
def matrices_for(seed,f,d):
    z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz')
    it,iv=z['train_idx'],z['idx'];v=[np.load(ROOT/f'p95_work/features_{seed}_{f}_{k}.npz') for k in range(5)]
    j=np.concatenate([r['iv'] for r in v[:4]]);order=np.argsort(j);t=np.sort(it)
    assert np.array_equal(j[order],t) and np.array_equal(v[4]['iv'],iv)
    A,C,p=[np.concatenate([r[k] for r in v[:4]])[order] for k in ['A','C','p']]
    B,D,pv=[v[4][k] for k in ['A','C','p']]
    y=d.discount.iloc[t].to_numpy(float);return t,iv,A,C,p,B,D,pv,y,z['T4']

def predict_aligned(A,C,p,y,B,D,pv,T4,train_idx,d):
    # The source calibration learns ONLY from inner-cross-fitted surrogate inputs;
    # the target anchor T4 is available without labels at external prediction time.
    # Evaluate no alignment, replacing only p, and translating all first 3 point predictions.
    # HGB ordinal fit once and query all variants for controlled comparison.
    cuts=CUTS;r=len(cuts)
    def xx(a,p):
        c=np.tile(cuts,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    z=xx(C,p);lab=(np.repeat(y,r)<=np.tile(cuts,len(y))).astype(int)
    model=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=19,min_samples_leaf=90,l2_regularization=15,
         learning_rate=.055,monotonic_cst=[0]*C.shape[1]+[1]*4,random_state=95).fit(z,lab)
    pred={};allf={}
    def run(c,q):
        F=np.maximum.accumulate(model.predict_proba(xx(c,q))[:,1].reshape(len(c),r),axis=1)
        return np.array([np.interp(GRID,cuts,f) for f in F])
    allf['ord_noalign']=run(D,pv)
    for w in [.5,1.]:
        pa=(1-w)*pv+w*T4;dt=pa-pv
        dq=D.copy();dq[:,0]=pa
        allf[f'ord_p{w}']=run(dq,pa)
        dq[:,1:3]=np.maximum(0,dq[:,1:3]+dt[:,None])
        allf[f'ord_shift{w}']=run(dq,pa)
    for k,F in allf.items():pred[k]=median(F)
    # Conditional lognormal & direct median residual offset applied to better teacher.
    for w in [0,.5,1.]:
        pa=(1-w)*pv+w*T4;dq=D.copy();dq[:,:3]=np.maximum(0,dq[:,:3]+(pa-pv)[:,None])
        pred[f'param{w}']=median(param_cdf(C,y,p,dq,pa,lam=.09))
    m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=100,max_leaf_nodes=7,min_samples_leaf=35,
        learning_rate=.05,l2_regularization=10,random_state=95).fit(C,y-p)
    for w in [0,.5,1.]:
        pa=(1-w)*pv+w*T4;dq=D.copy();dq[:,:3]=np.maximum(0,dq[:,:3]+(pa-pv)[:,None])
        pred[f'lad_shift{w}']=np.maximum(0,pa+m.predict(dq))
    return pred
def fit(seed,f,d):
    it,iv,A,C,p,B,D,pv,y,T4=matrices_for(seed,f,d)
    pred=predict_aligned(A,C,p,y,B,D,pv,T4,it,d)
    ref=pd.read_csv(ROOT/f'deliverables/P94/oof_{seed}.csv').set_index('idx').loc[iv]
    yv=d.discount.iloc[iv].to_numpy()
    a=pd.DataFrame(dict(idx=iv,fold=f,y=yv,P94=ref.P94.to_numpy(),T4=T4,**pred));a.to_csv(ROOT/f'p95_work/aligned_{seed}_{f}.csv',index=False)
    print('ALIGNED',seed,f,' '.join(f'{k}:{np.abs(v-yv).mean():.5f}' for k,v in pred.items()),flush=True)
if __name__=='__main__':
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    fit(84471613,1,d)
