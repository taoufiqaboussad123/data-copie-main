"""P98 learn conditional target distributions with counterfactual-milage priors."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p97_work'));sys.path.insert(0,str(ROOT/'deliverables/P96'))
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from neural import cached_arrays
from market_models import ordcal
from tail_specialist import fit_distribution
from calibration import CUTS,GRID,median
from concurrent.futures import ProcessPoolExecutor

def med(F):
    F=np.maximum.accumulate(np.clip(F,0,1),axis=1)
    return np.array([0 if r[0]>=.5 else .3 if r[1]>=.5 else np.interp(.5,r[1:],CUTS[1:]) for r in F])

def weight_ord(X,y,p,V,pv,anchor,weight=1.,focus=True):
    r=len(CUTS)
    def expand(a,p):
        c=np.tile(CUTS,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    W=np.where(X[:,5]>0,weight,1.)[:,None]*np.ones((len(X),r))
    if focus:W*=.25+2*np.exp(-abs(np.log1p(p[:,None])-np.log1p(CUTS)[None,:])/.6)
    model=HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,min_samples_leaf=85,l2_regularization=16,
        learning_rate=.055,monotonic_cst=[0]*X.shape[1]+[1]*4,random_state=98)
    model.fit(expand(X,p),(y[:,None]<=CUTS).ravel(),sample_weight=W.ravel()/W.mean())
    V=V.copy();V[:,:3]=np.maximum(0,V[:,:3]+(anchor-pv)[:,None])
    return med(model.predict_proba(expand(V,anchor))[:,1].reshape(len(V),r))

def prior_pool(F,missing,style):
    # F0 price-likelihood, F1 mileage-tilted posterior, F2 direct imputer,
    # F3 direct-tilted, F4 factual (known) donor, F5 pooled no-km, F6 natural missing-only.
    if style=='donor':
        miss=.15*F[:,0]+.25*F[:,1]+.15*F[:,2]+.25*F[:,3]+.20*F[:,5]
    else:
        miss=.10*F[:,1]+.15*F[:,3]+.35*F[:,5]+.40*F[:,6]
    norm=.65*F[:,4]+.35*F[:,5]
    return np.where(missing[:,None],miss,norm)

def offset_fit(X,y,p,V,pv,anchor,F,Fq,w=1.,style='donor',lam=.06):
    # A strong prior CDF, adjusted using reference-only observed labels.
    sm=X[:,5]>0;qm=V[:,5]>0;P=prior_pool(F,sm,style);Q=prior_pool(Fq,qm,style)
    v=V.copy();v[:,:3]=np.maximum(0,v[:,:3]+(anchor-pv)[:,None])
    # Lower capacity: use compact raw profile, selected economic/missing transfer summaries.
    imp=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=False)
    a=imp.fit_transform(X);b=imp.transform(v);ss=StandardScaler().fit(a);a=np.clip(ss.transform(a),-4,4);b=np.clip(ss.transform(b),-4,4)
    r=len(CUTS)
    def expand(Z,pr,F,p):
        n=len(Z);t=np.tile(CUTS,n);lt=np.log1p(t);v=np.repeat(p,r);x=np.repeat(Z,r,axis=0)
        ofs=logit(np.clip(pr,.002,.998)).ravel()
        f=logit(np.clip(F,.002,.998)).transpose(0,2,1).reshape(-1,F.shape[1])
        xx=np.column_stack([np.ones(len(t)),x,.5*np.maximum(x[:,:18],0),t/12,lt,(t-v)/10,
            lt-np.log1p(v),(t==0),(t==.3),ofs,f-ofs[:,None],
            .45*x[:,:23]*((lt-1.6)/1.25)[:,None],.4*x[:,:16]*(t==0)[:,None],
            .35*x[:,:16]*(t==.3)[:,None]])
        return xx,ofs
    Z,o=expand(a,P,F,p);B,oq=expand(b,Q,Fq,anchor)
    lab=(y[:,None]<=CUTS).ravel().astype(float)
    W=(np.where(sm,w,1.)[:,None]*(.35+1.5*np.exp(-abs(np.log1p(p[:,None])-np.log1p(CUTS)[None,:])/.7))).ravel();W/=W.mean()
    pen=np.ones(Z.shape[1]);pen[0]=.08
    def fun(beta):
        zz=o+Z@beta;pr=expit(zz)
        return np.mean(W*(np.logaddexp(0,zz)-lab*zz))+lam*(pen@beta**2),Z.T@(W*(pr-lab))/len(lab)+2*lam*pen*beta
    fit=minimize(fun,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':220,'ftol':1e-9})
    return med(expit(oq+B@fit.x).reshape(len(V),r))

def pred(C,y,p,D,pv,T4,P97,M,Mq,N,Nq,F,Fq):
    # P97 is an external anchor only; source features were generated from inner reference.
    full=np.column_stack([C,M,N]);fq=np.column_stack([D,Mq,Nq])
    red=np.column_stack([C[:,:37],M,N]);rq=np.column_stack([D[:,:37],Mq,Nq])
    # A reduced donor feature basis with coarse profiles reduces high-dimensional overfit.
    sel=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    compact=np.column_stack([C[:,:37],M,N[:,sel]]);cq=np.column_stack([D[:,:37],Mq,Nq[:,sel]])
    out={}
    for key,i in [('prior',0),('tilt',1),('directImpute',2),('upper',3),('factual',4),('pool',5),('missonly',6)]:out[key]=med(Fq[:,i])
    for key,style in [('donor','donor'),('natural','natural')]:out[f'pool_{key}']=med(prior_pool(Fq,D[:,5]>0,style))
    anchor=.5*(T4+P97)
    for key,X,V in [('full',full,fq),('reduced',red,rq),('compact',compact,cq)]:
        for w in [1.,4.,8.]:
            out[f'log_{key}_{w}']=median(fit_distribution(X,y,p,V,pv,'log',weight=w,lam=.075))
        if key!='full':
            for w in [1.,4.]:out[f'ord_{key}_{w}']=weight_ord(X,y,p,V,pv,anchor,w)
        else:out[f'ord_{key}_1.0']=weight_ord(X,y,p,V,pv,anchor,1.)
    for style in ['donor','natural']:
        for w in [1.,5.]:
            for lam in [.04,.12]:
                out[f'offset_{style}_{w}_{lam}']=offset_fit(compact,y,p,cq,pv,anchor,F,Fq,w,style,lam)
    for key,tar in [('add',y-p),('log',np.log1p(y)-np.log1p(p))]:
        m=HistGradientBoostingRegressor(loss='absolute_error',max_iter=115,max_leaf_nodes=11,min_samples_leaf=35,
            l2_regularization=13,learning_rate=.055,random_state=98).fit(compact,tar,sample_weight=np.where(C[:,5]>0,4.,1.))
        r=m.predict(cq);out[f'lad_{key}']=np.maximum(0,pv+r if key=='add' else np.expm1(np.log1p(pv)+r))
    return out

def get_transfer(s,f,it,iv):
    zz=[np.load(ROOT/f'p98_work/transfer_{s}_{f}_{k}.npz') for k in range(5)]
    ii=np.concatenate([z['iv'] for z in zz[:4]]);o=np.argsort(ii)
    assert np.array_equal(ii[o],it) and np.array_equal(zz[4]['iv'],iv)
    return np.concatenate([z['N'] for z in zz[:4]])[o],zz[4]['N'],np.concatenate([z['F'] for z in zz[:4]])[o],zz[4]['F']

def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,F,Fq=get_transfer(s,f,it,iv)
    b=pd.read_csv(ROOT/f'deliverables/P97/oof_{s}.csv').set_index('idx').loc[iv]
    assert np.array_equal(b.id,q.id) and np.array_equal(b.y,q.discount)
    r=pred(C,tr.discount.to_numpy(),p,D,pv,T4,b.P97.to_numpy(),M,Mq,N,Nq,F,Fq)
    o=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P97=b.P97.to_numpy(),**r));o.to_csv(ROOT/f'p98_work/cal_{s}_{f}.csv',index=False)
    m=q.km.isna().to_numpy();y=o.y.to_numpy();p=o.P97.to_numpy()
    print(s,f,'P97',abs(y-p).mean(),'best_missing',sorted((abs(y[m]-(.6*p[m]+.4*v[m])).mean(),k) for k,v in r.items())[:3],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as ex:list(ex.map(run,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
