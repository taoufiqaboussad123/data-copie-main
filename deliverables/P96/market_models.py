import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
from p95_core import *
from tail_specialist import fit_distribution
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor

def ordcal(C,y,p,D,pv,qanchor,focus=False):
    r=len(CUTS)
    def xx(a,p):
        c=np.tile(CUTS,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    W=np.ones((len(p),r))
    if focus:W=.25+np.exp(-np.abs(np.log1p(p[:,None])-np.log1p(CUTS)[None,:])/.55)*2
    m=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=19,min_samples_leaf=90,l2_regularization=15,
         learning_rate=.055,monotonic_cst=[0]*C.shape[1]+[1]*4,random_state=95)
    m.fit(xx(C,p),(y[:,None]<=CUTS).ravel(),sample_weight=W.ravel()/W.mean())
    da=D.copy();da[:,:3]=np.maximum(0,da[:,:3]+(qanchor-pv)[:,None])
    F=np.maximum.accumulate(m.predict_proba(xx(da,qanchor))[:,1].reshape(len(da),r),axis=1)
    return median(np.array([np.interp(GRID,CUTS,f) for f in F]))
from sklearn.linear_model import LogisticRegression
from calibration import design
def hurdle(X,y,p,V,pv,anchors,weight=1.,focus=False):
    # Fit the zero/low hurdle and joint conditional positive-tail CDF separately.
    w=np.where(X[:,5]>.5,weight,1.)
    heads=[]
    for t in [y==0,y<=.3]:
        m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=13,min_samples_leaf=35,
                l2_regularization=12,learning_rate=.055,random_state=96).fit(X,t,sample_weight=w)
        a,b=design(X,X);mr=LogisticRegression(C=.4,max_iter=450,fit_intercept=False).fit(a,t,sample_weight=w)
        heads.append((m,mr))
    cut=CUTS[2:];r=len(cut);it=y>.3
    def xx(a,p):
        c=np.tile(cut,len(a));v=np.repeat(p,r)
        return np.column_stack([np.repeat(a,r,axis=0),c,np.log1p(c),c-v,np.log1p(c)-np.log1p(v)])
    W=np.repeat(w[it,None],r,axis=1)
    if focus:W*=.25+2*np.exp(-np.abs(np.log1p(p[it,None])-np.log1p(cut)[None,:])/.65)
    model=HistGradientBoostingClassifier(max_iter=145,max_leaf_nodes=19,min_samples_leaf=70,l2_regularization=15,
        learning_rate=.06,monotonic_cst=[0]*X.shape[1]+[1]*4,random_state=96)
    model.fit(xx(X[it],p[it]),(y[it,None]<=cut).ravel(),sample_weight=W.ravel()/W.mean())
    out={}
    for k,pa in anchors.items():
        da=V.copy();da[:,:3]=np.maximum(0,da[:,:3]+(pa-pv)[:,None]);_,b=design(X,da)
        pr=[]
        for m,mr in heads:pr.append(.65*m.predict_proba(da)[:,1]+.35*mr.predict_proba(b)[:,1])
        p0,low=pr[0],np.maximum(pr[0],pr[1])
        F=np.maximum.accumulate(model.predict_proba(xx(da,pa))[:,1].reshape(len(da),r),axis=1)
        F=np.column_stack([p0,low,low[:,None]+(1-low[:,None])*F])
        out[k]=median(np.array([np.interp(GRID,CUTS,v) for v in F]))
    return out
def combine(P95,P94,missing,tail,ordp,focused,hurdle_p):
    target=.25*(ordp+focused)+.5*hurdle_p
    return np.where(missing,.75*P95+.25*tail,np.where(P94>.3,.75*P95+.25*target,P95))

def final_predict(C,y,p,D,pv,T4,P94,P95,M,Mq,missing):
    X=np.column_stack([C,M]);V=np.column_stack([D,Mq])
    K=np.column_stack([C[:,:37],M]);Kq=np.column_stack([D[:,:37],Mq])
    tail=median(fit_distribution(K,y,p,Kq,pv,'log',weight=6.,lam=.06))
    ordp=ordcal(X,y,p,V,pv,.5*(T4+P94))
    focused=ordcal(X,y,p,V,pv,.5*(T4+P94),True)
    hp=hurdle(X,y,p,V,pv,{'mix95':.5*(P95+T4)})['mix95']
    return combine(P95,P94,missing,tail,ordp,focused,hp),tail,ordp,focused,hp
