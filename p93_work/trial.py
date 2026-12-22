"""Exploratory P93 comparisons; same-fold grouped calibrators."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deliverables'))
import p92_advanced_spatial_hurdle as old
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri,expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')
D=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')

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

def lad(A,y,p,B,pv,lam=.035):
    a,b=design(A,B);r=y-p;delta=.18
    penalty=np.ones(a.shape[1]);penalty[0]=.01
    def f(w):
        z=a@w-r;v=np.sqrt(z*z+delta*delta)
        return v.mean()+lam*np.sum(penalty*w*w),a.T@(z/v)/len(r)+2*lam*penalty*w
    fit=minimize(f,np.zeros(a.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':500,'ftol':1e-10})
    return np.clip(pv+b@fit.x,0,100)

def logitprobs(a,b,y):
    out=[]
    for t in [y==0,y<=.3]:
        m=LogisticRegression(C=.5,max_iter=400,fit_intercept=False,solver='lbfgs').fit(a,t)
        out.append(m.predict_proba(b)[:,1])
    return out[0],np.maximum(out[0],out[1])

def parametric(A,y,p,B,pv,lam=.045):
    a,b=design(A,B)
    p0,low=logitprobs(a,b,y)
    # Gaussian distribution for log-discount above .3, location and scale conditioned on features.
    it=y>.3;z=np.log(np.maximum(y[it]-.3,.09));a1=a[it]
    # fixed offset avoids re-learning price effect from only 400 tail calibration rows
    off=np.log1p(p[it]);offv=np.log1p(pv)
    scidx=np.r_[0,1,4,5,6,7,8,13,14,15,16,17,20,21,22]
    scidx=scidx[scidx<a.shape[1]];c=a1[:,scidx];cv=b[:,scidx]
    n,m=a1.shape[1],c.shape[1]
    pen=np.ones(n);pen[0]=.01;pen2=np.ones(m);pen2[0]=.01
    def f(w):
        beta=w[:n];gamma=w[n:]
        r=z-off-a1@beta
        logsd=np.clip(c@gamma,-2,1.5); sd2=np.exp(2*logsd);wtd=r*r/sd2
        g1=-(a1.T@(r/sd2))/len(r)+2*lam*pen*beta
        g2=(c.T@((1-wtd)*((c@gamma>-2)&(c@gamma<1.5))))/len(r)+.15*pen2*gamma
        return np.mean(logsd+.5*wtd)+lam*np.sum(pen*beta*beta)+.075*np.sum(pen2*gamma*gamma),np.r_[g1,g2]
    w=np.zeros(n+m);w[0]=np.median(z-off);w[n]=np.log(max(.3,np.std(z-off)))
    fit=minimize(f,w,jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-10})
    mu=offv+b@fit.x[:n];sd=np.exp(np.clip(cv@fit.x[n:],-2,1.5))
    tau=np.clip((.5-low)/np.maximum(1-low,1e-6),.002,.5)
    tail=.3+np.exp(np.clip(mu+sd*ndtri(tau),-4,4.5))
    return np.clip(np.where(p0>=.5,0,np.where(low>=.5,.3,tail)),0,100)

CUTS=np.array([0,.3,.6,1,1.5,2,3,4,5,6,8,10,12,15,18,22,28,36,45])
def ordinal(A,y,p,B,pv,C=.4):
    a,b=design(A,B)
    # Shared CDF conditional on covariates; threshold interactions with base and selected features.
    def expand(x,p):
        r=len(CUTS);t=np.tile(CUTS,len(x));p=np.repeat(p,r)
        a=np.repeat(x,r,axis=0); lt=np.log1p(t); lp=np.log1p(p)
        xcut=(lt-1.7)/1.3
        main=np.column_stack([t/10,lt,(t-p)/10,lt-lp,(t==0),(t==.3)])
        s=a[:,[1,2,4,5,6,7,8,14,15,16,18,19,20,21]]
        return np.column_stack([a,main,.5*s*xcut[:,None],.5*np.maximum(xcut,0)[:,None]*s])
    Z=expand(a,p);V=expand(b,pv)
    lab=(np.repeat(y,len(CUTS))<=np.tile(CUTS,len(y))).astype(int)
    mod=LogisticRegression(C=C,max_iter=400,fit_intercept=False).fit(Z,lab,sample_weight=np.full(len(lab),1/len(CUTS)))
    F=mod.predict_proba(V)[:,1].reshape(len(b),-1)
    F=np.maximum.accumulate(F,axis=1)
    return np.array([0 if x[0]>=.5 else .3 if x[1]>=.5 else np.interp(.5,x,CUTS) for x in F])

def calc(X,S,E,L,V,p,y,it,iv):
    # Existing reference exact.
    b=old.calibrate(X[it],y[it],p[it],X[iv],p[iv],ordinal=False)['distmix']
    # New economic information and target-lag summaries, retaining the original spatial fields.
    Z=np.column_stack([X,E,L])
    Zsmall=np.column_stack([S,E,L])
    enrich=old.calibrate(Z[it],y[it],p[it],Z[iv],p[iv],ordinal=False)['distmix']
    compact=old.calibrate(Zsmall[it],y[it],p[it],Zsmall[iv],p[iv],ordinal=False)['distmix']
    # Additive location regression, full CDF and parametric tail.
    A=np.column_stack([S,E,L])
    la=lad(A[it],y[it],p[it],A[iv],p[iv])
    pa=parametric(A[it],y[it],p[it],A[iv],p[iv])
    ordi=ordinal(A[it],y[it],p[it],A[iv],p[iv])
    cands=dict(T4=p[iv],P92=b,econ_hgb=enrich,compact_hgb=compact,lad=la,param=pa,ordinal=ordi,
               econ_mix=(b+enrich)/2,compact_mix=(b+compact)/2,lad_mix=(b+la)/2,
               param_mix=(b+pa)/2,ordinal_mix=(b+ordi)/2,all_mix=(b+enrich+compact+la+pa+ordi)/6)
    return cands

if __name__=='__main__':
    import time
    rows=[]
    for seed in old.SEEDS:
        for f in range(1,6):
            path=ROOT/f'p93_work/feature_{seed}_{f}.npz'
            while not path.exists():time.sleep(1)
            z=np.load(path,allow_pickle=False)
            X,S,E,L,V,p,idx=(z[k] for k in ('X','S','E','L','V','p','idx'))
            y=D.discount.to_numpy()[idx];g=D.seller_id.to_numpy()[idx]
            preds={}
            for a,b in GroupKFold(5).split(p,groups=g):
                r=calc(X,S,E,L,V,p,y,a,b)
                for k,v in r.items():preds.setdefault(k,np.full(len(p),np.nan))[b]=v
            df=pd.DataFrame(dict(id=D.id.iloc[idx].to_numpy(),idx=idx,y=y,**preds))
            df.to_csv(ROOT/f'p93_work/pred_{seed}_{f}.csv',index=False)
            loss0=np.abs(y-preds['P92'])
            for k,v in preds.items():
                loss=np.abs(y-v)
                rows.append(dict(seed=seed,fold=f,model=k,mae=loss.mean(),gain=(loss0-loss).mean()))
            pd.DataFrame(rows).to_csv(ROOT/'p93_work/trial_results.csv',index=False)
            print(seed,f,sorted([(k,round(np.abs(y-v).mean(),4)) for k,v in preds.items()],key=lambda x:x[1]),flush=True)
