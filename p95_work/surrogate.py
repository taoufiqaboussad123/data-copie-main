"""Honest nested calibration using a new reproducible sklearn surrogate, NOT historical T4."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P94'))
import numpy as np,pandas as pd
from scipy.special import ndtri
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from calibration import GRID,CUTS,TAUS,median,from_quant,hgb_cdf
from features import calc_economic
from specialist import spatial,expert
from spatial_fields import base,CUT
from p92_advanced_spatial_hurdle import nonspatial
from concurrent.futures import ProcessPoolExecutor

def rank_pit(y,probs):
    rng=np.random.default_rng(9501);r=rng.random(len(y));pit=np.empty(len(y))
    for i,v in enumerate(y):
        f=np.maximum.accumulate(probs[i])
        if v==0:pit[i]=r[i]*f[0]
        elif v==.3:pit[i]=f[0]+r[i]*(f[1]-f[0])
        else:pit[i]=np.interp(v,np.r_[.3,CUT[2:],45.],np.r_[f[1],f[2:],1.])
    return np.clip(pit,.002,.998)

def fields(tr,q):
    # Group OOF ordinal prob, fit on reference only; PIT computed only for reference rows.
    probs,pq=base(tr,q);y=tr.discount.to_numpy(float);pit=rank_pit(y,probs)
    rr=np.column_stack([(y[:,None]<=CUT)-probs,ndtri(pit),
                        (pit<=.25)-.25,(pit<=.5)-.5,(pit<=.75)-.75])
    gr=tr.seller_id.to_numpy();gq=q.seller_id.to_numpy()
    city=tr.city.to_numpy();cq=q.city.to_numpy();xy=tr[['lat','lon']].to_numpy();xq=q[['lat','lon']].to_numpy()
    priv=tr.seller_type.eq('private').to_numpy();flex=tr.price_firm.eq(0).to_numpy()
    na=tr.km.isna().to_numpy(float);naq=q.km.isna().to_numpy(float)
    age=tr.reg_year.to_numpy(float);ageq=q.reg_year.to_numpy(float)
    output=np.zeros((len(q),44));loc=np.full(len(q),.5)
    for c in np.unique(cq):
        a=np.flatnonzero((city==c)&priv&flex);b=np.flatnonzero(cq==c)
        if len(a):
            assert not set(gr[a])&set(gq[b])
            da=cdist(xy[a],xy[a]);db=cdist(xq[b],xy[a]);z=rr[a];mu=z.mean(0);z=z-mu
            for k,(scale,inter) in enumerate([(.006,False),(.018,False),(.01,True)]):
                Ka=np.exp(-.5*(da/scale)**2);Kb=np.exp(-.5*(db/scale)**2)
                if inter:
                    Ka*=.4+.6*np.exp(-2*np.abs(na[a,None]-na[a][None,:])-np.abs(age[a,None]-age[a][None,:])/8)
                    Kb*=.4+.6*np.exp(-2*np.abs(naq[b,None]-na[a][None,:])-np.abs(ageq[b,None]-age[a][None,:])/8)
                coef=cho_solve(cho_factor(Ka+np.eye(len(a))*2.5),z)
                output[b,k*11:(k+1)*11]=mu+Kb@coef
            w=np.exp(-.5*(db/.012)**2)
            order=np.argsort(pit[a]);ws=w[:,order]+3/len(a);cum=np.cumsum(ws,axis=1)
            loc[b]=pit[a][order[np.argmax(cum>=cum[:,-1,None]/2,axis=1)]]
        a=np.flatnonzero((city==c)&(~priv)&flex)
        if len(a):
            ds=cdist(xq[b],xy[a]);same=gq[b,None]==gr[a][None,:];ds[same]=np.inf
            w=np.exp(-.5*(ds/.012)**2);valid=~same
            prior=valid.astype(float)@rr[a]/np.maximum(valid.sum(1)[:,None],1)
            output[b,33:]=(w@rr[a]+4*prior)/(w.sum(1)[:,None]+4)
    return pq,output,loc

def feats(tr,q):
    # Query's labels are erased before ANY reference model is called.
    q=q.copy();q['discount']=np.nan
    assert not set(tr.id)&set(q.id)
    s=expert(tr,q)
    pq,F,loc=fields(tr,q)
    e=calc_economic(tr,q);g=spatial(tr,q);raw=nonspatial(q)
    p=s['mix'];dist=s['dist'];direct=s['direct']
    # Order: every row is independent of other query labels, fixed numeric features.
    A=np.column_stack([p,dist,direct,q.price_firm,q.seller_type.eq('dealer'),q.km.isna(),2019-q.reg_year,
        np.log(np.where(q.price_mad<1000,q.price_mad*1000,q.price_mad)),q.n_photos,np.log1p(q.desc_length),
        q.service_history.eq('oui'),q.service_history.eq('non'),np.log1p(q.km),loc,s['p0'],s['low'],
        s['tailq'],e,g,pq,F,raw])
    compact=np.column_stack([A[:,:30],pq,F[:,np.r_[0,1,3,4,7,9,11+np.array([0,1,3,4,7,9]),22+np.array([0,1,3,4,7,9]),33+np.array([0,1,3,4,7,9])]],raw[:,:7]])
    return A,compact,p

def fit_head(A,y,p,B,pv,leaves,niter):
    def clf(t):
        m=HistGradientBoostingClassifier(max_iter=niter,max_leaf_nodes=leaves,min_samples_leaf=35,
             l2_regularization=12,learning_rate=.055,random_state=95)
        m.fit(A,t);return m.predict_proba(B)[:,1]
    p0=clf(y==0);low=np.maximum(p0,clf(y<=.3));tail=y>.3;qq=[]
    for tau in TAUS:
        m=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=niter,max_leaf_nodes=leaves,
             min_samples_leaf=30,l2_regularization=12,learning_rate=.055,random_state=95)
        m.fit(A[tail],y[tail]-p[tail]);qq.append(np.maximum(.3,pv+m.predict(B)))
    return from_quant(p0,low,np.maximum.accumulate(np.column_stack(qq),axis=1),max(40,y.max()))

def fit_ordinal(A,y,p,B,pv):
    cuts=CUTS;r=len(cuts)
    def xx(a,p):
        c=np.tile(cuts,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    z=xx(A,p);lab=(np.repeat(y,r)<=np.tile(cuts,len(y))).astype(int)
    m=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=19,min_samples_leaf=90,l2_regularization=15,
         learning_rate=.055,monotonic_cst=[0]*A.shape[1]+[1]*4,random_state=95)
    m.fit(z,lab);F=np.maximum.accumulate(m.predict_proba(xx(B,pv))[:,1].reshape(len(B),r),axis=1)
    return np.array([np.interp(GRID,cuts,f) for f in F])

def cal(A,C,y,p,B,D,pv,full=True):
    fc=fit_head(C,y,p,D,pv,7,105)
    if not full:return {'compact':median(fc)}
    fa=fit_head(A,y,p,B,pv,12,125)
    fo=fit_ordinal(C,y,p,D,pv)
    m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=150,max_leaf_nodes=12,min_samples_leaf=35,
        learning_rate=.05,l2_regularization=10,random_state=95).fit(A,y-p)
    direct=np.maximum(0,pv+m.predict(B))
    F=(2*fc+2*fa+fo)/5
    return dict(compact=median(fc),wide=median(fa),ordinal=median(fo),pooled=median(F),
                direct=direct,calibrated=.75*median(F)+.25*direct)

def piece(job):
    seed,f,part,it,iv=job
    path=ROOT/f'p95_work/features_{seed}_{f}_{part}.npz'
    if path.exists():
        v=np.load(path);assert np.array_equal(v['it'],it) and np.array_equal(v['iv'],iv)
        return part,iv,v['A'],v['C'],v['p']
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    A,C,p=feats(d.iloc[it],d.iloc[iv]);assert np.isfinite(p).all()
    np.savez_compressed(path,it=it,iv=iv,A=A,C=C,p=p)
    print('features',seed,f,part,len(it),len(iv),'base MAE',np.abs(d.discount.iloc[iv]-p).mean(),flush=True)
    return part,iv,A,C,p

def jobs_for(seed,f,d):
    z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz')
    it,iv=z['train_idx'],z['idx'];assert not np.intersect1d(it,iv).size
    assert np.array_equal(d.id.iloc[iv].to_numpy(str),z['id'])
    folds=[]
    for j,(a,b) in enumerate(GroupKFold(4).split(it,groups=d.seller_id.iloc[it])):
        assert not set(d.seller_id.iloc[it[a]])&set(d.seller_id.iloc[it[b]])
        folds.append((seed,f,j,it[a],it[b]))
    return folds+[(seed,f,4,it,iv)]

def evaluate(seed,f,parts,d):
    z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{seed}_{f}.npz')
    it,iv=z['train_idx'],z['idx'];q=[j for j in parts if j[0]==4][0];_,qidx,B,D,pv=q
    p0=[j for j in parts if j[0]!=4];ii=np.concatenate([j[1] for j in p0]);order=np.argsort(ii)
    assert np.array_equal(ii[order],np.sort(it));assert np.array_equal(qidx,iv)
    A=np.concatenate([j[2] for j in p0])[order];C=np.concatenate([j[3] for j in p0])[order];p=np.concatenate([j[4] for j in p0])[order]
    t=np.sort(it);y=d.discount.iloc[t].to_numpy()
    ref=pd.read_csv(ROOT/f'deliverables/P94/oof_{seed}.csv').set_index('idx').loc[iv]
    result={'T4':z['T4'],'P94':ref.P94.to_numpy(),'base':pv}
    # Reference 800 calibration from randomized seller groups, separate from all query rows.
    groups=d.seller_id.iloc[t].to_numpy();ug=np.random.default_rng(95+f).permutation(np.unique(groups));cs=np.cumsum([sum(groups==g) for g in ug])
    sel=np.isin(groups,ug[:np.searchsorted(cs,800)+1])
    for size,mask in [('800',sel),('4000',np.ones(len(y),bool))]:
        r=cal(A[mask],C[mask],y[mask],p[mask],B,D,pv,full=size=='4000')
        for k,v in r.items():result[k+'_'+size]=v
    yv=d.discount.iloc[iv].to_numpy()
    df=pd.DataFrame(dict(idx=iv,fold=f,y=yv,**result));df.to_csv(ROOT/f'p95_work/oof_{seed}_{f}.csv',index=False)
    print('RESULT',seed,f,' '.join(f'{k}:{np.abs(v-yv).mean():.5f}' for k,v in result.items()),flush=True)
    return df

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    runs=[(84471613,1)] if args.pilot else [(s,f) for s in (84471613,84471614) for f in range(1,6)]
    with ProcessPoolExecutor(max_workers=5) as ex:
        for seed,f in runs:
            # Parallel computation of all five independent reference/query sets.
            jobs=jobs_for(seed,f,d);parts=list(ex.map(piece,jobs))
            evaluate(seed,f,parts,d)
