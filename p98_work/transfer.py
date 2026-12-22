"""P98 probabilistic mileage counterfactual and known-mileage donor CDF.
Only reference rows fit every model; query targets are removed immediately.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P96'))
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from scipy.special import ndtr
from market_features import matrix,normalize
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import GroupKFold
from calibration import CUTS,GRID,median
TAU=[.10,.30,.50,.70,.90]
CENTS=np.array(TAU)
def raw(tr,q):
    # No mileage or mileage-missing flag in these features.
    A,B,c=matrix(tr,q);ix=[0]+list(range(4,A.shape[1]))
    A=A[:,ix];B=B[:,ix];c=[c[k] for k in ix]
    def extra(d):
        price=np.exp(normalize(d));v=d.version.fillna('').astype(str)
        return np.column_stack([d.lat,d.lon,d.title_length,d.ad_hour,d.ad_weekday,
              np.abs(price/1000-np.round(price/1000)),d.version.isna(),d.seats.isna(),d.doors.isna()])
    return np.column_stack([A,extra(tr)]),np.column_stack([B,extra(q)]),c+[False]*9

def regr(A,y,B,cat,loss='squared_error',quantile=None,leaves=17,nit=95,w=None,mono=None):
    kw={'quantile':quantile} if quantile is not None else {}
    m=HistGradientBoostingRegressor(loss=loss,max_iter=nit,max_leaf_nodes=leaves,min_samples_leaf=22,
        learning_rate=.075,l2_regularization=10,categorical_features=cat,monotonic_cst=mono,random_state=98,**kw)
    m.fit(A,y,sample_weight=w)
    return m.predict(B),m

def classifier(A,y,B,cat,w=None,leaves=15,nit=100):
    if np.unique(y).size==1:return np.repeat(float(y[0]),len(B))
    m=HistGradientBoostingClassifier(max_iter=nit,max_leaf_nodes=leaves,min_samples_leaf=25,
         learning_rate=.065,l2_regularization=10,categorical_features=cat,random_state=98)
    m.fit(A,y,sample_weight=w);return m.predict_proba(B)[:,1]

def cdf_head(A,y,B,cat,w=None):
    # Hurdle probabilities and flexibly varying tail mean and dispersion.
    p0=classifier(A,y==0,B,cat,w);low=np.maximum(p0,classifier(A,y<=.3,B,cat,w))
    t=y>.3;z=np.log(y[t]-.3);ww=None if w is None else w[t]
    mn,m=regr(A[t],z,B,cat,leaves=15,nit=100,w=ww)
    residual=z-m.predict(A[t])
    var,_=regr(A[t],np.square(residual),B,cat,leaves=7,nit=65,w=ww)
    base=np.average(np.square(residual),weights=ww)
    sd=np.sqrt(np.maximum(.15,.65*var+.35*base))*1.10
    F=low[:,None]+(1-low[:,None])*ndtr((np.log(CUTS[2:]-.3)[None,:]-mn[:,None])/sd[:,None])
    return np.column_stack([p0,low,F])

def med(F):
    F=np.maximum.accumulate(np.clip(F,0,1),axis=1)
    return np.array([0 if r[0]>=.5 else .3 if r[1]>=.5 else np.interp(.5,r[1:],CUTS[1:]) for r in F])

def features(tr,q):
    q=q.copy();q['discount']=np.nan
    assert not set(tr.id)&set(q.id)
    A,B,cat=raw(tr,q);n=len(B);y=tr.discount.to_numpy(float)
    p=normalize(tr);pv=normalize(q);k=np.log1p(tr.km.to_numpy(float));kv=np.log1p(q.km.to_numpy(float));known=np.isfinite(k)
    # Covariate-only mileage prior, and direct conditional imputer using observed price.
    Ap=np.column_stack([A,p]);Bp=np.column_stack([B,pv]);cp=cat+[False]
    kprior=[];kdirect=[]
    for tau in TAU:
        a,_=regr(A[known],k[known],B,cat,'quantile',tau,leaves=15,nit=90)
        b,_=regr(Ap[known],k[known],Bp,cp,'quantile',tau,leaves=15,nit=90)
        kprior.append(a);kdirect.append(b)
    prior=np.sort(np.column_stack(kprior),axis=1);direct=np.sort(np.column_stack(kdirect),axis=1)
    # Price likelihood given counterfactual mileage. The same hedonic model is
    # evaluated at all prior quantiles, with a monotonic mileage-price relation.
    ak=np.column_stack([A[known],k[known]]);cc=cat+[False]
    bk=np.column_stack([np.repeat(B,len(TAU),axis=0),prior.ravel()])
    pk,pr_model=regr(ak,p[known],bk,cc,'absolute_error',leaves=19,nit=130,mono=[0]*A.shape[1]+[-1])
    pk=pk.reshape(n,len(TAU));res=p[known]-pr_model.predict(ak)
    scale=max(.35,float(np.sqrt(np.mean(res**2))))*1.2
    ll=-.5*((pv[:,None]-pk)/scale)**2;prob=np.exp(ll-ll.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
    tilt=np.exp(2*(CENTS-.5));probt=prob*tilt[None,:];probt/=probt.sum(1,keepdims=True)
    # Known-mileage donor expert trained on actual km but never missing rows.
    # Missing query rows get a mixture over plausible counterfactual km.
    # Known query rows are also evaluated at imputed km to provide a distinct no-km expert.
    kgrid=np.column_stack([prior,direct, np.where(np.isfinite(kv),kv,direct[:,2])])
    Q=len(kgrid[0]);aa=np.column_stack([Ap[known],k[known]])
    bb=np.column_stack([np.repeat(Bp,Q,axis=0),kgrid.ravel()])
    fc=cdf_head(aa,y[known],bb,cp+[False]).reshape(n,Q,len(CUTS))
    priorF=(fc[:,:5,:]*prob[:,:,None]).sum(1)
    tiltF=(fc[:,:5,:]*probt[:,:,None]).sum(1)
    directF=fc[:,5:10,:].mean(1);upperF=(fc[:,5:10,:]*(tilt/tilt.sum())[None,:,None]).sum(1)
    # Domain shared model with missing indicator: learns selection on all reference labels.
    aa=np.column_stack([Ap,~known]);bb=np.column_stack([Bp,np.isnan(kv)])
    poolF=cdf_head(aa,y,bb,cp+[False],w=np.where(~known,3.,1.))
    # Model fitted only to the natural missing-km regime. Low capacity, partial pooling comes later.
    missingF=cdf_head(Ap[~known],y[~known],Bp,cp)
    out=[(prior*prob).sum(1),(prior*probt).sum(1),prior[:,4]-prior[:,0],direct[:,2],direct[:,4]-direct[:,0],
         direct[:,2]-prior[:,2],pv-pk[:,2],pk[:,0]-pk[:,4],np.log1p(np.sum(prob**2,axis=1)), 
         classifier(Ap,~known,Bp,cp), np.where(np.isfinite(kv),kv-direct[:,2],np.nan)]
    # Broad profiles rather than just median to convey uncertainty on 0 and .3 masses.
    fs=[priorF,tiltF,directF,upperF,fc[:,-1,:],poolF,missingF]
    for F in fs:
        out.extend([med(F),F[:,0],F[:,1],F[:,7],F[:,11],F[:,14]])
    return np.column_stack(out),np.stack(fs,axis=1)

def run(job):
    s,f,k,it,iv,is_test=job
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    q=pd.read_csv(ROOT/'artifacts/data/test.csv',usecols=lambda c:c!='n_messages') if is_test else d.iloc[iv]
    path=(ROOT/f'p98_work/test_transfer_{k}.npz') if s==0 else (ROOT/f'p98_work/transfer_{s}_{f}_{k}.npz')
    if path.exists():return
    N,F=features(d.iloc[it],q)
    np.savez_compressed(path,it=it,iv=iv,id=q.id.to_numpy(str),N=N,F=F)
    print('transfer',s,f,k,flush=True)

if __name__=='__main__':
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages');jj=[]
    for s in [84471613,84471614]:
        for f in range(1,6):
            for k in range(5):
                with np.load(ROOT/f'p95_work/features_{s}_{f}_{k}.npz') as a:
                    jj.append((s,f,k,a['it'].copy(),a['iv'].copy(),False))
    # Test features are also needed if selected. No labels for test.
    for k in range(5):
        with np.load(ROOT/f'p95_work/testfeatures_{k}.npz') as a:
            jj.append((0,0,k,a['it'].copy(),a['iv'].copy(),k==4))
    with ProcessPoolExecutor(max_workers=8) as ex:list(ex.map(run,jj))
