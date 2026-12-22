"""Inner-cross-fitted economic + spatial direct probability/tail expert."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables'))
import p92_advanced_spatial_hurdle as old
from build import calc_economic
from pit_transport import matrices
import pandas as pd,numpy as np
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
def spatial(tr,q):
    xy=tr[['lat','lon']].to_numpy();qxy=q[['lat','lon']].to_numpy()
    city=tr.city.to_numpy();qc=q.city.to_numpy();seller=tr.seller_id.to_numpy();qs=q.seller_id.to_numpy()
    dealer=tr.seller_type.eq('dealer').to_numpy();flex=tr.price_firm.eq(0).to_numpy();y=tr.discount.to_numpy(float)
    result=np.zeros((len(q),2*2*6))
    for c in np.unique(qc):
        a=np.flatnonzero((city==c)&flex);b=np.flatnonzero(qc==c)
        if not len(a):continue
        ds=cdist(qxy[b],xy[a]);same=qs[b,None]==seller[a][None,:];ds[same]=np.inf
        k=0
        for mode in [False,True]:
            m=(dealer[a]==mode)
            for scale in [.007,.02]:
                for target,keep in [(y[a]==0,m),(y[a]==.3,m&(y[a]>0)),
                    (y[a]<=.3,m),(np.log1p(y[a]),m),(np.log1p(y[a]),m&(y[a]>.3)),
                    (y[a]>=10,m)]:
                    w=np.exp(-.5*(ds[:,keep]/scale)**2);valid=(~same[:,keep]).astype(float)
                    prior=valid@target[keep]/np.maximum(valid.sum(axis=1),1)
                    result[b,k]=(w@target[keep]+3*prior)/(w.sum(axis=1)+3);k+=1
    return result

def expert(tr,q):
    A,B=matrices(tr,q)
    groups=tr.seller_id.to_numpy()
    E=np.zeros((len(tr),6));G=np.zeros((len(tr),24))
    for a,b in GroupKFold(4).split(tr,groups=groups):
        E[b]=calc_economic(tr.iloc[a],tr.iloc[b]);G[b]=spatial(tr.iloc[a],tr.iloc[b])
    X=np.column_stack([A,E,G]);V=np.column_stack([B,calc_economic(tr,q),spatial(tr,q)])
    y=tr.discount.to_numpy(float)
    def clf(t):
        m=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=30,
                learning_rate=.06,l2_regularization=10,random_state=93)
        m.fit(X,t);return m.predict_proba(V)[:,1]
    p0=clf(y==0);low=np.maximum(p0,clf(y<=.3))
    tail=y>.3
    qq=[]
    taus=np.array([.025,.075,.15,.25,.35,.5,.65,.8])
    for tau in taus:
        m=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=140,max_leaf_nodes=15,
              min_samples_leaf=25,l2_regularization=10,learning_rate=.06,random_state=93)
        m.fit(X[tail],np.log(y[tail]-.3))
        qq.append(.3+np.exp(m.predict(V)))
    qq=np.maximum.accumulate(np.array(qq).T,axis=1)
    tau=np.clip((.5-low)/np.maximum(1-low,1e-6),0,.5)
    dist=np.array([np.interp(u,taus,r) for u,r in zip(tau,qq)])
    dist=np.where(p0>=.5,0,np.where(low>=.5,.3,dist))
    model=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=160,max_leaf_nodes=15,
        min_samples_leaf=25,l2_regularization=10,learning_rate=.06,random_state=93)
    model.fit(X,np.log1p(y));direct=np.maximum(0,np.expm1(model.predict(V)))
    return dict(p0=p0,low=low,tailq=qq,dist=dist,direct=direct,mix=.5*(dist+direct))

if __name__=='__main__':
    D=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    rows=[]
    for seed in old.SEEDS:
        for f in range(1,6):
            z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz',allow_pickle=False)
            it,iv=z['train_idx'],z['idx'];assert np.array_equal(D.id.iloc[iv].to_numpy(str),z['id'])
            r=expert(D.iloc[it],D.iloc[iv])
            np.savez_compressed(ROOT/f'p93_work/specialist_{seed}_{f}.npz',idx=iv,**r)
            y=D.discount.to_numpy()[iv]
            rows.extend(dict(seed=seed,fold=f,model=k,mae=np.abs(y-v).mean()) for k,v in r.items() if k in ['dist','direct','mix'])
            pd.DataFrame(rows).to_csv(ROOT/'p93_work/specialist_results.csv',index=False)
            print(seed,f,[(k,np.abs(y-v).mean()) for k,v in r.items() if k in ['dist','direct','mix']],flush=True)
