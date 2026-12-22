"""P98 distributional regression with a structural zero and latent censored mixture.
Fits exclusively on 4k reference OOF rows; P97 used only at query.
Censoring at 0.35 is a modeling hypothesis, not a proven generation mechanism.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p97_work'));sys.path.insert(0,str(ROOT/'deliverables/P96'))
import numpy as np,pandas as pd
from scipy.special import log_ndtr,ndtr,expit,logsumexp
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from calibration import GRID,median
from neural import cached_arrays
from calibrate_transfer import get_transfer
from concurrent.futures import ProcessPoolExecutor

def trans(y,kind):
    if kind=='raw':return y/5
    if kind=='asinh':return np.arcsinh(y/3)
    return np.log1p(y)

def inv(z,kind):
    if kind=='raw':return z*5
    if kind=='asinh':return 3*np.sinh(z)
    return np.expm1(z)

def basis(X,V):
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
    a=im.fit_transform(X);b=im.transform(V);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    # Smooth hinge effects and regime interactions, moderate capacity.
    j=np.r_[0:3,6:10,12:24]
    def fun(z,r):
        g=r[:,3:6];u=z[:,j]
        return np.column_stack([np.ones(len(z)),z,.65*np.maximum(u,0),.45*np.maximum(-u-1,0),.45*np.einsum('ij,ik->ijk',g,u).reshape(len(z),-1)])
    return fun(a,X),fun(b,V)

def fit_mixture(X,y,p,V,pv,anchor,kind,components=2,w=1.,lam=.06,nll=True):
    # Query can be shifted toward the historical teacher, but no query y is accepted.
    v=V.copy();v[:,:3]=np.maximum(0,v[:,:3]+(anchor-pv)[:,None]);a,b=basis(X,v)
    wt=np.where(X[:,5]>0,w,1.);wt/=wt.mean()
    # Structural zero; smooth classifier pool.
    lr=LogisticRegression(C=.35,max_iter=500,fit_intercept=False).fit(a,y==0,sample_weight=wt)
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=11,min_samples_leaf=35,l2_regularization=13,
        learning_rate=.06,random_state=98).fit(X,y==0,sample_weight=wt)
    p0=.55*lr.predict_proba(b)[:,1]+.45*m.predict_proba(v)[:,1]
    i=y>0;z=trans(y[i],kind);is_cens=y[i]<=.3;th=trans(.35,kind)
    aa=a[i];ww=wt[i];ww/=ww.mean()
    # A positive conditional-quantile prior (C[:,21]) rather than unconditional median.
    off=trans(np.maximum(.4,X[i,21]),kind);offq=trans(np.maximum(.4,V[:,21]),kind)
    # Gate and scale use a compact basis, location sees all profiles.
    jj=np.r_[0:25];jj=jj[jj<a.shape[1]]
    r=aa[:,jj];rq=b[:,jj]
    n=aa.shape[1];k=r.shape[1];K=components
    pen=np.ones(n);pen[0]=.025;ps=np.ones(k);ps[0]=.025
    # Low component uses a shared prior and free intercept; high component has its own slope.
    def unpack(t):return t[:K*n].reshape(K,n),t[K*n:K*n+K*k].reshape(K,k),t[K*n+K*k:]
    def fun(t):
        mu,ls,gate=unpack(t)
        loc=off[:,None]+aa@mu.T;raw=r@ls.T;sd=np.exp(np.clip(raw,-2.5,2))
        err=(z[:,None]-loc)/sd;u=(th-loc)/sd
        ll=-np.log(sd)-.5*err**2-.5*np.log(2*np.pi)
        lc=log_ndtr(u)
        ll=np.where(is_cens[:,None],lc,ll)
        if K==2:
            eta=r@gate;pi=expit(eta);lp=np.column_stack([-np.logaddexp(0,-eta),-np.logaddexp(0,eta)])
        else:lp=np.zeros_like(ll)
        l=ll+lp;den=logsumexp(l,axis=1);resp=np.exp(l-den[:,None]);W=ww[:,None]*resp/len(z)
        mills=np.exp(np.clip(-.5*u**2-.5*np.log(2*np.pi)-lc,-50,40))
        dm=np.where(is_cens[:,None],mills/sd,-err/sd)
        ds=np.where(is_cens[:,None],u*mills,1-err**2)*((raw>-2.5)&(raw<2))
        gm=(aa.T@(W*dm)).T+2*lam*pen*mu
        gs=(r.T@(W*ds)).T+.20*ps*ls
        val=-np.mean(ww*den)+lam*np.sum(pen*mu**2)+.10*np.sum(ps*ls**2)
        if K==2:
            gg=r.T@(ww*(pi-resp[:,0]))/len(z)+.16*ps*gate;val+=.08*(ps@gate**2)
        else:gg=np.zeros(0)
        return val,np.r_[gm.ravel(),gs.ravel(),gg]
    x0=np.zeros(K*n+K*k+(k if K==2 else 0))
    base=np.median(z-off);scale=max(.25,np.std(z-off))
    mu,ls,gate=unpack(x0)
    mu[:,0]=base+(np.array([-scale,.30*scale]) if K==2 else 0)
    ls[:,0]=np.log(scale)
    opt=minimize(fun,x0,jac=True,method='L-BFGS-B',options={'maxiter':350,'ftol':1e-9})
    mu,ls,gate=unpack(opt.x);loc=offq[:,None]+b@mu.T;sd=np.exp(np.clip(rq@ls.T,-2.5,2))
    if K==2:pi=expit(rq@gate);mix=np.column_stack([pi,1-pi])
    else:mix=np.ones((len(V),1))
    gc=trans(GRID[1:]+.05,kind)
    F=np.sum(mix[:,:,None]*ndtr((gc[None,None,:]-loc[:,:,None])/sd[:,:,None]),axis=1)
    F=p0[:,None]+(1-p0[:,None])*F
    return np.column_stack([p0,F])

def pred(C,y,p,D,pv,T4,P97,M,Mq,N,Nq):
    Nsel=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    xx={'core':(np.column_stack([C,M]),np.column_stack([D,Mq])),
        'plus':(np.column_stack([C[:,:37],M,N[:,Nsel]]),np.column_stack([D[:,:37],Mq,Nq[:,Nsel]]))}
    anchor=.5*(T4+P97);out={}
    for name,(X,V) in xx.items():
        for kind in ['raw','asinh','log']:
            for k in [1,2]:
                out[f'{name}_{kind}_{k}_1']=median(fit_mixture(X,y,p,V,pv,anchor,kind,k,1.,lam=.055))
                if k==2:out[f'{name}_{kind}_{k}_5']=median(fit_mixture(X,y,p,V,pv,anchor,kind,k,5.,lam=.075))
    return out

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,F,Fq=get_transfer(s,f,it,iv)
    b=pd.read_csv(ROOT/f'deliverables/P97/oof_{s}.csv').set_index('idx').loc[iv]
    assert np.array_equal(b.id,q.id)
    r=pred(C,tr.discount.to_numpy(),p,D,pv,T4,b.P97.to_numpy(),M,Mq,N,Nq)
    o=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P97=b.P97.to_numpy(),**r));o.to_csv(ROOT/f'p98_work/mixture_{s}_{f}.csv',index=False)
    print(s,f,'best',sorted((abs(o.y-(.75*o.P97+.25*v)).mean(),k) for k,v in r.items())[:3],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=8) as ex:list(ex.map(run,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
