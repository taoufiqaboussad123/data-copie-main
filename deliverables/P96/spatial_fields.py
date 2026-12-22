import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtri
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from calibration import hgb_cdf,param_cdf,median,GRID
from p93_run import arrays,take
from p92_advanced_spatial_hurdle import nonspatial,calibrate
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
CUT=np.array([0,.3,2,5,10,15,22])
def base(tr,q):
    def x(d):
        return np.column_stack([nonspatial(d),d.price_firm,d.seller_type.eq('dealer'),d.km.isna(),d.price_mad%1000==0])
    A=x(tr);B=x(q);y=tr.discount.to_numpy();r=len(CUT)
    def expl(a):
        t=np.tile(CUT,len(a));return np.column_stack([np.repeat(a,r,axis=0),t,np.log1p(t)])
    lab=(np.repeat(y,r)<=np.tile(CUT,len(y))).astype(int)
    def model(a,b):
        m=HistGradientBoostingClassifier(max_iter=145,max_leaf_nodes=19,min_samples_leaf=65,l2_regularization=12,
            learning_rate=.06,monotonic_cst=[0]*A.shape[1]+[1,1],random_state=94)
        m.fit(expl(A[a]),lab.reshape(len(y),r)[a].ravel())
        return m.predict_proba(expl(b))[:,1].reshape(len(b),r)
    oof=np.zeros((len(y),r))
    for a,b in GroupKFold(4).split(A,groups=tr.seller_id):
        oof[b]=model(a,A[b])
    return oof,model(np.arange(len(y)),B)

def field(tr,q,pit):
    probs,pq=base(tr,q)
    y=tr.discount.to_numpy();r=(y[:,None]<=CUT).astype(float)-probs
    # Add PIT shape scores (not only mean transformed rank).
    rr=np.column_stack([r,ndtri(np.clip(pit,.005,.995)),np.asarray(pit)<=.25,np.asarray(pit)<=.5,np.asarray(pit)<=.75])
    rr[:,8:]-=np.array([.25,.5,.75])
    gr=tr.seller_id.to_numpy();gq=q.seller_id.to_numpy()
    city=tr.city.to_numpy();cq=q.city.to_numpy()
    xy=tr[['lat','lon']].to_numpy();xq=q[['lat','lon']].to_numpy()
    priv=tr.seller_type.eq('private').to_numpy();flex=tr.price_firm.eq(0).to_numpy()
    na=tr.km.isna().to_numpy().astype(float);naq=q.km.isna().to_numpy().astype(float)
    age=tr.reg_year.to_numpy(float);ageq=q.reg_year.to_numpy(float)
    output=np.zeros((len(q),rr.shape[1]*4))
    for c in np.unique(cq):
        a=np.flatnonzero((city==c)&priv&flex);b=np.flatnonzero(cq==c)
        assert not (set(gr[a])&set(gq[b]))
        da=cdist(xy[a],xy[a]);db=cdist(xq[b],xy[a])
        # Kriging on residuals, with moderate ridge to protect against local label noise.
        # Two scales, with and without interaction in mileage/age.
        z=rr[a];mu=z.mean(0);z=z-mu
        for k,(scale,inter) in enumerate([(.006,False),(.018,False),(.01,True)]):
            Ka=np.exp(-.5*(da/scale)**2);Kb=np.exp(-.5*(db/scale)**2)
            if inter:
                Ka*=.4+.6*np.exp(-np.abs(na[a,None]-na[a][None,:])*2.-np.abs(age[a,None]-age[a][None,:])/8)
                Kb*=.4+.6*np.exp(-np.abs(naq[b,None]-na[a][None,:])*2.-np.abs(ageq[b,None]-age[a][None,:])/8)
            coef=cho_solve(cho_factor(Ka+np.eye(len(a))*2.5),z)
            output[b,k*rr.shape[1]:(k+1)*rr.shape[1]]=mu+Kb@coef
        # Dealer residual field, excluding all advertisements from query seller.
        a=np.flatnonzero((city==c)&(~priv)&flex)
        if len(a):
            dis=cdist(xq[b],xy[a]);same=gq[b,None]==gr[a][None,:];dis[same]=np.inf
            w=np.exp(-.5*(dis/.012)**2)
            valid=~same;prior=valid.astype(float)@rr[a]/np.maximum(valid.sum(1)[:,None],1)
            output[b,3*rr.shape[1]:]=(w@rr[a]+4*prior)/(w.sum(1)[:,None]+4)
    return np.column_stack([pq,output]),output

