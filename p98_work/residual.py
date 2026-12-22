"""P98 median correction around an inner proxy of P97.
Proxy constructed from reference-only crossfitted calibrated experts P97 v2.
Inner feature dependencies are not fully nested; outer queries are untouched.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p97_work'));sys.path.insert(0,str(ROOT/'deliverables/P96'))
import numpy as np,pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy.special import expit
from neural import cached_arrays
from calibrate_transfer import get_transfer
from concurrent.futures import ProcessPoolExecutor
Q=np.array([-2.,-1.5,-1.,-.7,-.5,-.35,-.2,-.1,0,.1,.2,.35,.5,.7,1.,1.5,2.])
def scale(C,anchor,kind):
    if kind=='relative':return np.maximum(1.,1.+anchor)
    # positive-tail spread. It remains large even on near-zero baseline.
    return np.maximum(1.5,.5*(C[:,23]-C[:,17]))
def proxies(r,tr,p):
    m=tr.km.isna().to_numpy();pf=(tr.seller_type.eq('private')&tr.price_firm.eq(0)).to_numpy()
    b=np.where(m,.45*p+.55*r['param_missing'],.45*p+.35*r['ordinal']+.20*r['param'])
    a=np.where(pf,.75*b+.25*r['geo_kernel'],b)
    c=np.where(m,.15*p+.65*r['param_missing']+.20*r['ordinal'],.15*p+.45*r['ordinal']+.20*r['param']+.20*r['geo_kernel'])
    return {'proxy':a,'strong':c,'surrogate':p}
def design(C,V,p,anchor):
    ix=np.r_[np.arange(37),np.arange(68,C.shape[1])]
    A=C[:,ix];B=V[:,ix]
    A=np.column_stack([A,p]);B=np.column_stack([B,anchor])
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    a=imp.fit_transform(A);b=imp.transform(B);s=StandardScaler().fit(a);a=np.clip(s.transform(a),-4,4);b=np.clip(s.transform(b),-4,4)
    def mat(Z,raw):
        u=Z[:,:25];g=raw[:,3:6]
        return np.column_stack([np.ones(len(Z)),Z,.5*np.maximum(u,0),.4*np.einsum('ij,ik->ijk',g,u).reshape(len(Z),-1)])
    return mat(a,C),mat(b,V)
def ordinal(C,y,pa,V,anchor,kind,weight):
    s=scale(C,pa,kind);sq=scale(V,anchor,kind)
    r=len(Q)
    def expand(x,p,s):
        c=np.tile(Q,len(x));pp=np.repeat(p,r);ss=np.repeat(s,r);cut=pp+c*ss
        return np.column_stack([np.repeat(x,r,axis=0),pp,ss,c,cut,np.log1p(np.maximum(0,cut)),(cut>=0),(cut>=.3)])
    lab=(y[:,None]<=pa[:,None]+s[:,None]*Q).ravel()
    W=(np.where(C[:,5]>0,weight,1.)[:,None]*(.3+1.5*np.exp(-abs(Q)[None,:]/.5))).ravel()
    m=HistGradientBoostingClassifier(max_iter=105,max_leaf_nodes=13,min_samples_leaf=80,l2_regularization=16,learning_rate=.055,random_state=98,
      monotonic_cst=[0]*(C.shape[1]+2)+[1]*5).fit(expand(C,pa,s),lab,sample_weight=W/W.mean())
    F=np.maximum.accumulate(m.predict_proba(expand(V,anchor,sq))[:,1].reshape(len(V),r),axis=1)
    rhat=np.array([np.interp(.5,f,Q) for f in F]);return np.maximum(0,anchor+sq*rhat)

def smooth_lad(X,y,p,V,anchor,kind,lam=.06,w=1.):
    s=scale(X,p,kind);v=scale(V,anchor,kind);a,b=design(X,V,p,anchor)
    z=(y-p)/s;ww=np.where(X[:,5]>0,w,1.)*np.sqrt(s);ww/=ww.mean()
    pen=np.ones(a.shape[1]);pen[0]=.1;delta=.07
    def f(beta):
        r=z-a@beta;g=np.sqrt(r*r+delta*delta)
        return np.mean(ww*g)+lam*(pen@beta**2),-a.T@(ww*r/g)/len(z)+2*lam*pen*beta
    fit=minimize(f,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-10})
    return np.maximum(0,anchor+v*(b@fit.x))

def pred(C,y,p,D,pv,T4,P97,M,Mq,N,Nq,tr,r):
    sel=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    X=np.column_stack([C,M,N[:,sel]]);V=np.column_stack([D,Mq,Nq[:,sel]])
    out={}
    for key,pr in proxies(r,tr,p).items():
        for kind in ['relative','tail']:
            for w in [1.,4.]:
                out[f'{key}_{kind}_ord_{w}']=ordinal(X,y,pr,V,P97,kind,w)
                for lam in [.05,.15]:
                    out[f'{key}_{kind}_lad_{w}_{lam}']=smooth_lad(X,y,pr,V,P97,kind,lam,w)
    return out
def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,F,Fq=get_transfer(s,f,it,iv)
    z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(it,z['idx']);r={k:z[k] for k in z.files if k!='idx'}
    b=pd.read_csv(ROOT/f'deliverables/P97/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(b.id,q.id)
    a=pred(C,tr.discount.to_numpy(),p,D,pv,T4,b.P97.to_numpy(),M,Mq,N,Nq,tr,r)
    o=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P97=b.P97.to_numpy(),**a));o.to_csv(ROOT/f'p98_work/residual_{s}_{f}.csv',index=False)
    print(s,f,'best',sorted((abs(o.y-(.75*o.P97+.25*v)).mean(),k) for k,v in a.items())[:3],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as ex:list(ex.map(run,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
