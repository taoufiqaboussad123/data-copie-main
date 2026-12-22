import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri,ndtr
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import p92_advanced_spatial_hurdle as old
def design(A,B):
    """Shrinkage additive basis. Numerical transformations fitted on calibration train."""
    imp=SimpleImputer(strategy='median',add_indicator=False)
    a=imp.fit_transform(A);b=imp.transform(B)
    ss=StandardScaler().fit(a);a=np.clip(ss.transform(a),-5,5);b=np.clip(ss.transform(b),-5,5)
    # Knots for most predictive p,t3,s11, firm/dealer, km, price, and spatial.
    hcols=[0,1,2,6,7,12,13,14,15,16,17,19,20,21,22,23]
    hcols=[c for c in hcols if c<a.shape[1]]
    def basis(x,orig):
        # Explicitly retain group interactions with age, relative price and spatial signal.
        g=np.nan_to_num(orig[:,[3,4,5]],nan=0)
        u=x[:,[0,1,2,6,7,12,13,14,15]+list(range(16,min(24,x.shape[1])))]
        inter=np.einsum('ij,ik->ijk',g,u).reshape(len(x),-1)*.5
        return np.column_stack([np.ones(len(x)),x,.65*np.maximum(x[:,hcols],0),.45*np.maximum(-x[:,hcols]-1,0),inter])
    return basis(a,A),basis(b,B)

def logitprobs(a,b,y):
    out=[]
    for t in [y==0,y<=.3]:
        m=LogisticRegression(C=.5,max_iter=400,fit_intercept=False,solver='lbfgs').fit(a,t)
        out.append(m.predict_proba(b)[:,1])
    return out[0],np.maximum(out[0],out[1])

CUTS=np.array([0,.3,.6,1,1.5,2,3,4,5,6,8,10,12,15,18,22,28,36,45])
GRID=np.r_[0,.3,np.arange(.4,45.01,.1)]
TAUS=np.array([.025,.075,.15,.25,.35,.5,.65,.8,.9])

def from_quant(p0,low,qq,hi):
    F=np.zeros((len(p0),len(GRID)))
    F[:,0]=p0;F[:,1]=low
    for i in range(len(p0)):
        v=np.r_[.3,qq[i],max(hi,qq[i,-1]+.1)]
        u=np.r_[0,TAUS,1]
        # Ensure tied knots represent the upper probability at that value.
        v=np.maximum.accumulate(v)
        f=np.interp(GRID[2:],v,u)
        F[i,2:]=low[i]+(1-low[i])*f
    return np.maximum.accumulate(np.clip(F,0,1),axis=1)

def hgb_cdf(X,y,p,V,pv):
    p0=old.classifier(X,y==0,V);low=np.maximum(p0,old.classifier(X,y<=.3,V))
    tail=y>.3;qq=[]
    for tau in TAUS:
        q=HistGradientBoostingRegressor(loss='quantile',quantile=tau,max_iter=80,max_leaf_nodes=5,min_samples_leaf=25,
             learning_rate=.05,l2_regularization=8,random_state=92)
        q.fit(X[tail],y[tail]-p[tail]);qq.append(np.maximum(.3,pv+q.predict(V)))
    qq=np.maximum.accumulate(np.array(qq).T,axis=1)
    return from_quant(p0,low,qq,max(40,y.max()))

def param_cdf(A,y,p,B,pv,lam=.045):
    a,b=design(A,B);p0,low=logitprobs(a,b,y)
    it=y>.3;z=np.log(np.maximum(y[it]-.3,.09));a1=a[it]
    off=np.log1p(p[it]);offv=np.log1p(pv)
    scidx=np.r_[0,1,4,5,6,7,8,13,14,15,16,17,20,21,22];scidx=scidx[scidx<a.shape[1]]
    c=a1[:,scidx];cv=b[:,scidx];n,m=a1.shape[1],c.shape[1]
    pen=np.ones(n);pen[0]=.01;pen2=np.ones(m);pen2[0]=.01
    def f(w):
        beta=w[:n];gamma=w[n:];r=z-off-a1@beta;raw=c@gamma
        logsd=np.clip(raw,-2,1.5);sd2=np.exp(2*logsd);wtd=r*r/sd2
        g1=-(a1.T@(r/sd2))/len(r)+2*lam*pen*beta
        g2=(c.T@((1-wtd)*((raw>-2)&(raw<1.5))))/len(r)+.15*pen2*gamma
        return np.mean(logsd+.5*wtd)+lam*np.sum(pen*beta*beta)+.075*np.sum(pen2*gamma*gamma),np.r_[g1,g2]
    w=np.zeros(n+m);w[0]=np.median(z-off);w[n]=np.log(max(.3,np.std(z-off)))
    fit=minimize(f,w,jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-10})
    mu=offv+b@fit.x[:n];sd=np.exp(np.clip(cv@fit.x[n:],-2,1.5))
    F=np.zeros((len(B),len(GRID)));F[:,0]=p0;F[:,1]=low
    F[:,2:]=low[:,None]+(1-low[:,None])*ndtr((np.log(GRID[2:]-.3)[None,:]-mu[:,None])/sd[:,None])
    return F

def ordinal_cdf(A,y,p,B,pv,C=.4):
    a,b=design(A,B)
    def expand(x,p):
        r=len(CUTS);t=np.tile(CUTS,len(x));p=np.repeat(p,r)
        a=np.repeat(x,r,axis=0);lt=np.log1p(t);lp=np.log1p(p);xcut=(lt-1.7)/1.3
        main=np.column_stack([t/10,lt,(t-p)/10,lt-lp,(t==0),(t==.3)])
        s=a[:,[1,2,4,5,6,7,8,14,15,16,18,19,20,21]]
        return np.column_stack([a,main,.5*s*xcut[:,None],.5*np.maximum(xcut,0)[:,None]*s])
    lab=(np.repeat(y,len(CUTS))<=np.tile(CUTS,len(y))).astype(int)
    m=LogisticRegression(C=C,max_iter=400,fit_intercept=False).fit(expand(a,p),lab,sample_weight=np.full(len(lab),1/len(CUTS)))
    f=np.maximum.accumulate(m.predict_proba(expand(b,pv))[:,1].reshape(len(b),-1),axis=1)
    return np.array([np.interp(GRID,CUTS,x) for x in f])

def median(F):
    # Return exact atoms (not an interpolation through a jump).
    return np.array([0 if r[0]>=.5 else .3 if r[1]>=.5 else np.interp(.5,r[1:],GRID[1:]) for r in F])

def infer(X,S,E,L,p,y,it,iv):
    Z=np.column_stack([X,E,L]);A=np.column_stack([S,E,L])
    fs=[hgb_cdf(X[it],y[it],p[it],X[iv],p[iv]),
        hgb_cdf(Z[it],y[it],p[it],Z[iv],p[iv]),
        hgb_cdf(A[it],y[it],p[it],A[iv],p[iv]),
        param_cdf(A[it],y[it],p[it],A[iv],p[iv]),
        ordinal_cdf(A[it],y[it],p[it],A[iv],p[iv])]
    mean=np.mean(fs,axis=0)
    med=np.median(fs,axis=0)
    weighted=(fs[0]+fs[1]+2*fs[2]+2*fs[3]+fs[4])/7
    return {'cdf_mean':median(mean),'cdf_median':median(med),'cdf_weighted':median(weighted),
            'cdf_hgbonly':median(np.mean(fs[:3],axis=0)),
            'cdf_low':mean[:,1],'cdf_zero':mean[:,0],'cdf_weighted_low':weighted[:,1],'cdf_weighted_zero':weighted[:,0]}

def aux_matrix(S,E,L,V,t,s):
    T=np.column_stack([t[k] for k in ['curve_anchor','curve_median','curve_slope','u_conditional','u_gp','trans_conditional','q_conditional','u_cond_median']])
    M=np.column_stack([s[k] for k in ['p0','low','dist','direct','tailq']])
    # Raw seller and vehicle metadata not included in P92, compact selection.
    R=V[:,[3,4,5,6,7,10,11,12,13,14,15,16,19]]
    return np.column_stack([S,E,L,T,M]),np.column_stack([S,E,L,T,M,R])


def predict(X,S,E,L,V,t,s,y,p,A,B,Q,R,W,tv,sv,pv):
    """Fit using one calibration set; no query labels are accepted.
    The training arrays and query arrays have the same feature order.
    """
    Z=np.column_stack([X,E,L]);C=np.column_stack([S,E,L])
    Zq=np.column_stack([A,Q,R]);Cq=np.column_stack([B,Q,R])
    f0=hgb_cdf(X,y,p,A,pv)
    f1=hgb_cdf(Z,y,p,Zq,pv)
    f2=hgb_cdf(C,y,p,Cq,pv)
    f3=param_cdf(C,y,p,Cq,pv)
    f4=ordinal_cdf(C,y,p,Cq,pv)
    pooled=(f0+f1+2*f2+2*f3+f4)/7
    d=median(pooled)
    _,full=aux_matrix(S,E,L,V,t,s)
    _,fullq=aux_matrix(B,Q,R,W,tv,sv)
    a=old.calibrate(full,y,p,fullq,pv,ordinal=False)['distmix']
    return {'P93_CDF':d,'P93_AUX':a,'P93':.75*d+.25*a}
