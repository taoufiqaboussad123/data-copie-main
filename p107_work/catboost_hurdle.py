"""P107 fixed hurdle pilot, prepared for an approved offline local runtime.

No network, model download, test data, or submission code. Run only after
the execution environment issue is resolved. Existing output is never replaced.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deliverables/P106'))
from p107_foundation_benchmark import matrix, SHA

TAUS=np.array([.025,.075,.15,.25,.35,.5,.65,.8,.9])
GRID=np.r_[0.,.3,np.arange(.4,45.01,.1)]

def median(F):
    return np.array([0. if r[0]>=.5 else .3 if r[1]>=.5 else np.interp(.5,r[1:],GRID[1:]) for r in F])

def hurdle(tr,q):
    assert 'discount' not in q
    _,_,C,D,ci=matrix(tr,q)
    y=tr.discount.to_numpy(float)
    cfg=dict(iterations=600,depth=5,learning_rate=.045,l2_leaf_reg=8,random_seed=107,
             verbose=False,allow_writing_files=False,thread_count=4,task_type='CPU')
    probs=[]
    for cut in (0.,.3):
        target=(y<=cut).astype(int)
        m=CatBoostClassifier(loss_function='Logloss',**cfg)
        m.fit(C,target,cat_features=ci)
        probs.append(m.predict_proba(D)[:,1]);del m
    p0,low=probs[0],np.maximum(probs[0],probs[1]);tail=y>.3
    loss='MultiQuantile:alpha='+','.join(str(x) for x in TAUS)
    m=CatBoostRegressor(loss_function=loss,**cfg)
    m.fit(C.loc[tail],y[tail],cat_features=ci)
    qq=np.maximum.accumulate(np.clip(m.predict(D),float(y[tail].min()),float(y[tail].max())),axis=1)
    assert qq.shape==(len(q),len(TAUS))
    F=np.empty((len(q),len(GRID)));F[:,0]=p0;F[:,1]=low
    for i in range(len(q)):
        v=np.r_[.3,qq[i],max(40.,float(y.max()),qq[i,-1]+.1)];u=np.r_[0.,TAUS,1.]
        F[i,2:]=low[i]+(1-low[i])*np.interp(GRID[2:],v,u)
    assert np.isfinite(F).all() and ((F>=0)&(F<=1)).all() and (np.diff(F,axis=1)>=-1e-12).all()
    return F,p0,low,qq

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--all',action='store_true');a=ap.parse_args()
    assert hashlib.sha256((ROOT/'data/train.csv').read_bytes()).hexdigest()==SHA
    d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
    jobs=json.loads((ROOT/'deliverables/P106/group_folds.json').read_text())
    a.out.mkdir(parents=True,exist_ok=False)
    base=pd.read_csv(ROOT/'deliverables/P106/P106_grouped_oof.csv').set_index('idx')
    for job in jobs:
        f=job['fold'];it,iv=np.array(job['train_idx']),np.array(job['valid_idx'])
        if not a.all and f not in (1,3):continue
        assert not np.intersect1d(it,iv).size and not set(d.iloc[it].seller_id)&set(d.iloc[iv].seller_id)
        t=time.time();tr=d.iloc[it];q=d.iloc[iv];F,p0,low,qq=hurdle(tr,q.drop(columns='discount'))
        with np.load(ROOT/f'p106_work/group_cdf_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv) and np.allclose(z['grid'],GRID)
            B=np.maximum.accumulate(z['pool_control'].astype(float),axis=1)
        b=base.loc[iv];assert np.array_equal(b.id.to_numpy(),q.id.to_numpy()) and np.allclose(b.y,q.discount)
        assert np.max(np.abs(median(B)-b.pool_control.to_numpy()))<1e-4,'P106 cached CDF/median parity'
        P=.5*(F+B)
        out=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),fold=f,y=q.discount.to_numpy(),catboost_hurdle=median(F),catboost_p106_cdf_pool=median(P)))
        out.to_csv(a.out/f'fold_{f}.csv',index=False)
        np.savez_compressed(a.out/f'cdf_{f}.npz',it=it,iv=iv,grid=GRID,p0=p0,low=low,qq=qq,taus=TAUS,catboost=F,pool=P)
        print(f,round(time.time()-t,1),{c:float(np.abs(out.y-out[c]).mean()) for c in ['catboost_hurdle','catboost_p106_cdf_pool']},flush=True)

if __name__=='__main__':main()
