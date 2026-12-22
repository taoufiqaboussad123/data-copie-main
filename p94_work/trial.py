import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'deliverables/P93'))
from p93_run import arrays,take
from calibration import design,logitprobs,median,GRID,CUTS,aux_matrix
from scipy.special import logit,expit,ndtr,logsumexp
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
CUT=np.r_[0,.3,.5,.8,1.2,1.7,2.3,3,4,5,6,7.5,9,11,14,18,24,32,45]
def ef(s,cut):
    levels=np.r_[0,.025,.075,.15,.25,.35,.5,.65,.8,1]
    out=np.array([np.interp(cut,np.r_[.3,z,max(45,z[-1]+1)],levels) for z in s['tailq']])
    out=s['low'][:,None]+(1-s['low'][:,None])*out
    out[:,0]=s['p0'];out[:,1]=s['low']
    return out

def expand(a,p,s,linear):
    r=len(CUT);c=np.tile(CUT,len(a));p=np.repeat(p,r);x=np.repeat(a,r,axis=0)
    lc=np.log1p(c);lp=np.log1p(p);l=(lc-1.6)/1.25
    f=logit(np.clip(ef(s,CUT).ravel(),.002,.998))
    core=np.column_stack([c/15,lc,lc-lp,(c-p)/10,f,(c==0),(c==.3),np.maximum(l,0)])
    if not linear:return np.column_stack([x,core[:,:5]])
    # Shared expert-odds effect with smooth variation across threshold.
    ii=[1,2,3,4,5,6,7,8,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29]
    z=x[:,[i for i in ii if i<x.shape[1]]]
    return np.column_stack([x,core,.45*z*l[:,None],.35*z*np.maximum(l,0)[:,None],
                             .3*z*(c==0)[:,None],.4*z*(c==.3)[:,None],.5*f*l])

def ordinals(A,y,p,s,B,pv,sv):
    a,b=design(A,B)
    lab=(np.repeat(y,len(CUT))<=np.tile(CUT,len(y))).astype(int)
    xa=expand(a,p,s,True);xb=expand(b,pv,sv,True)
    ans={}
    # Emphasize thresholds where decisions can change, while retaining a proper binary score for each cut.
    for C in [.12,.5,1.5]:
        m=LogisticRegression(C=C,max_iter=450,fit_intercept=False).fit(xa,lab,sample_weight=np.ones(len(lab))/len(CUT))
        f=np.maximum.accumulate(m.predict_proba(xb)[:,1].reshape(len(b),-1),axis=1)
        ans[f'ord{C}']=np.array([np.interp(GRID,CUT,g) for g in f])
    imp=SimpleImputer(strategy='median')
    u=imp.fit_transform(A);v=imp.transform(B)
    xa=expand(u,p,s,False);xb=expand(v,pv,sv,False)
    for leaves,it in [(7,100),(15,120)]:
        m=HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=it,l2_regularization=12,
            learning_rate=.055,min_samples_leaf=100,monotonic_cst=[0]*u.shape[1]+[1]*5,random_state=94)
        m.fit(xa,lab)
        f=np.maximum.accumulate(m.predict_proba(xb)[:,1].reshape(len(v),-1),axis=1)
        ans[f'tree{leaves}']=np.array([np.interp(GRID,CUT,g) for g in f])
    return ans

def mixture(A,y,p,B,pv):
    a,b=design(A,B);p0,low=logitprobs(a,b,y)
    tail=y>.3;z=np.log(y[tail]-.3)-np.log1p(p[tail]);u=a[tail];n=u.shape[1]
    # Compact gate and variance predictors; fixed train-only shrinkage.
    ii=[0,1,2,4,5,6,7,8,13,14,15,16,17,20,21,22,23,24,25,29,30,31]
    ii=[i for i in ii if i<n];v=u[:,ii];vq=b[:,ii];m=v.shape[1]
    pen=np.ones(n);pen[0]=.02;pe=np.ones(m);pe[0]=.02
    # Model shared heteroscedastic center plus two latent log-tail regimes.
    def loss(w):
        beta=w[:n];gam=w[n:n+m];gate=w[n+m:n+2*m];delta=w[-1]
        mu=u@beta;raw=v@gam;logs=np.clip(raw,-2,1.5);sd=np.exp(logs);g=v@gate
        r0=(z-mu+delta/2)/sd;r1=(z-mu-delta/2)/sd
        l0=-np.logaddexp(0,g)-logs-.5*r0*r0;l1=-np.logaddexp(0,-g)-logs-.5*r1*r1
        ll=np.logaddexp(l0,l1);rr=expit(l1-l0)
        gmu=((1-rr)*r0+rr*r1)/sd
        gsd=((1-rr)*r0*r0+rr*r1*r1-1)*((raw>-2)&(raw<1.5))
        gd=np.mean(((1-rr)*r0-rr*r1)/sd)/2
        lam=.06
        val=-ll.mean()+lam*(pen@beta**2)+.10*(pe@gam**2)+.10*(pe@gate**2)+.008*delta**2
        grad=np.r_[-u.T@gmu/len(z)+2*lam*pen*beta,-v.T@gsd/len(z)+.20*pe*gam,
            v.T@(expit(g)-rr)/len(z)+.20*pe*gate,gd+.016*delta]
        return val,grad
    fits=[]
    for delta in [.2,1.5]:
        w=np.zeros(n+2*m+1);w[0]=np.median(z);w[n]=np.log(max(.3,np.std(z)));w[-1]=delta
        fits.append(minimize(loss,w,jac=True,method='L-BFGS-B',bounds=[(None,None)]*(len(w)-1)+[(0,3.5)],options={'maxiter':250,'ftol':1e-9}))
    w=min(fits,key=lambda r:r.fun).x
    mu=np.log1p(pv)+b@w[:n];sd=np.exp(np.clip(vq@w[n:n+m],-2,1.5));g=expit(vq@w[n+m:n+2*m]);delta=w[-1]
    a0=(np.log(GRID[2:]-.3)[None,:]-mu[:,None])/sd[:,None]
    zf=(1-g[:,None])*ndtr(a0+delta/(2*sd[:,None]))+g[:,None]*ndtr(a0-delta/(2*sd[:,None]))
    return np.column_stack([p0,low,low[:,None]+(1-low[:,None])*zf])

def kernel(A,y,p,B,pv):
    # Smooth empirical conditional residual distributions, anchored at T4.
    imp=SimpleImputer(strategy='median');a=imp.fit_transform(A);b=imp.transform(B)
    sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    # Distance in compact structural/economic/spatial space, not direct target kNN.
    ix=[0,1,2,3,4,5,6,7,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32]
    ix=[i for i in ix if i<a.shape[1]]
    w=np.ones(len(ix));w[:6]=[2,1,1,2,2,2];w[6:8]=[1.3,1.3]
    ds=cdist(b[:,ix]*w,a[:,ix]*w,'sqeuclidean')
    # Conditional probabilities at atoms and continuous log residual from tail.
    r=np.log(np.maximum(.1,y-.3))-np.log1p(p);tail=y>.3
    ans={}
    for k in [40,100,180]:
        h=np.partition(ds,k-1,axis=1)[:,k-1];wt=np.exp(-ds/np.maximum(h[:,None],.001)*2.5)
        p0=wt@(y==0)/wt.sum(1);low=wt@(y<=.3)/wt.sum(1)
        order=np.argsort(r[tail]);rr=r[tail][order];W=wt[:,tail][:,order];cum=np.cumsum(W,axis=1)/W.sum(1)[:,None]
        G=np.log(GRID[2:]-.3)[None,:]-np.log1p(pv[:,None])
        F=np.array([np.interp(g,rr,c,left=0,right=1) for g,c in zip(G,cum)])
        ans[f'kernel{k}']=np.column_stack([p0,low,low[:,None]+(1-low[:,None])*F])
    return ans

def run(j):
    seed,f=j;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    idx,p,X,S,E,L,V,t,s=arrays(ROOT/'artifacts',d,seed,f,ROOT/'p93_work')
    y=d.discount.to_numpy()[idx];g=d.seller_id.to_numpy()[idx]
    aux,_=aux_matrix(S,E,L,V,t,s)
    compact=np.column_stack([S,E,L]);ref=pd.read_csv(ROOT/f'p93_work/portable/oof_{seed}.csv').set_index('idx').loc[idx]
    pred={k:ref[k].to_numpy() for k in ['T4','P92','P93','P93_CDF']}
    assert np.allclose(pred['T4'],p) and np.array_equal(y,ref.y)
    for a,b in GroupKFold(5).split(p,groups=g):
        fs=ordinals(aux[a],y[a],p[a],take(s,a),aux[b],p[b],take(s,b))
        fs['mixdist']=mixture(aux[a],y[a],p[a],aux[b],p[b])
        fs.update(kernel(compact[a],y[a],p[a],compact[b],p[b]))
        fs['ordpool']=np.mean([fs[k] for k in ['ord0.12','ord0.5','ord1.5']],axis=0)
        fs['newpool']=np.mean([fs[k] for k in ['ordpool','tree7','tree15','mixdist']],axis=0)
        for k,F in fs.items():pred.setdefault(k,np.zeros(len(y)))[b]=median(F)
    o=pd.DataFrame(dict(idx=idx,y=y,fold=f,**pred));o.to_csv(ROOT/f'p94_work/{seed}_{f}.csv',index=False)
    print(seed,f, ' '.join(f'{k}={np.abs(v-y).mean():.4f}' for k,v in pred.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
