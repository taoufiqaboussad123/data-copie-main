"""A joint multi-output censored-distribution boosting tree.
Each shallow tree partitions gate, latent concession location and log-scale
together. Leaves have separate Newton updates for three likelihood scores,
including the CDF likelihood for the 0.3 censored mass. No explicit seller ID
feature or unavailable column. Compare four configurations over ten folds.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for pth in ['p99_work','p100_work','p101_work']:sys.path.insert(0,str(ROOT/pth))
from structural import *
from scipy.special import log_ndtr,ndtr,ndtri,expit,logit
from calibration import GRID,median
from calibrate_hedonic import get_hed,compact
from sklearn.tree import DecisionTreeRegressor
from sklearn.impute import SimpleImputer
def design(tr,q,C,D,M,Mq,H,Hq,F,Fq,A,B):
    r,s,ca,cb=raw_design(tr,q);E,Eq=compact(H,M),compact(Hq,Mq)
    # Geometry: oblique rotations open up hard interactions in shallow trees.
    _,_,_,_,xy,xq=geo_basis(tr,q)
    def geo(x):
        th=np.arange(8)*np.pi/8
        return np.c_[x@np.c_[np.cos(th),np.sin(th)].T,(x*x).sum(1)]
    X=np.c_[C[:,:37],M,E,F,A,r,ca,geo(xy)];V=np.c_[D[:,:37],Mq,Eq,Fq,B,s,cb,geo(xq)]
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
    return im.fit_transform(X),im.transform(V)
def trans(x,kind):
    return x/5 if kind=='raw' else np.arcsinh(x/3)
def init(C,kind):
    p0=np.clip(C[:,14],.01,.99);lo=np.clip(C[:,15],p0,.995)
    quant=trans(np.maximum(.31,C[:,16:25]),kind)
    z=trans(.35,kind)
    # conditional CDF at .35 and median among y>.3 provide two location constraints.
    p=np.clip((lo-p0)/(1-p0),.015,.985)
    d=ndtri(.5+.5*p)-ndtri(p)
    sd=np.clip((quant[:,5]-z)/np.maximum(d,.12),.14,4.)
    # regularize strongly towards a robust scale based on positive quartiles
    s2=np.clip((quant[:,7]-quant[:,2])/1.7,.15,3.)
    sd=.55*sd+.45*s2
    mu=z-sd*ndtri(p)
    return np.c_[logit(p0),mu,np.log(sd)]
def fit(X,V,C,D,y,kind,depth,focus,seed=102):
    rng=np.random.default_rng(seed);Y=trans(y,kind);z=trans(.35,kind)
    zero=y==0;atom=(y>0)&(y<=.3);pos=y>0
    U=init(C,kind);Q=init(D,kind)
    wt=np.ones(len(y))
    if focus:wt=np.where(C[:,5]>.5,2.5,1.)
    wt/=wt.mean()
    snapshots={};pen=np.array([10.,12.,25.])
    for k in range(180):
        eta,mu,l=U.T;p=expit(eta);sd=np.exp(np.clip(l,-2.,1.8))
        e=(Y-mu)/sd;t=(z-mu)/sd
        mills=np.exp(np.clip(-.5*t*t-.5*np.log(2*np.pi)-log_ndtr(t),-40,30))
        gm=np.where(atom,mills/sd,-e/sd)*pos
        gs=np.where(atom,t*mills,1-e*e)*pos
        hm=np.where(atom,mills*(t+mills),1.)/(sd*sd)*pos
        hs=np.where(atom,-t*mills+t*t*mills*(t+mills),2*e*e)*pos
        g=np.c_[p-zero,gm,gs];h=np.c_[p*(1-p),hm,hs]
        h=np.maximum(h,0.)
        # clip gradients for protection against grossly inconsistent initial moments:
        # likelihood updates are bounded; no gradient based on query outcomes.
        g=np.clip(g,-12,12);h=np.clip(h,0,30)
        # Standardize three outputs before shared split discovery; divide by
        # sqrt Hessian for approximating Newton split improvement.
        direction=-g/np.sqrt(h+.25)
        direction/=np.maximum(direction.std(0),.1)
        direction[:,2]*=.55
        rows=rng.choice(len(X),int(len(X)*.82),replace=False)
        cols=np.sort(rng.choice(X.shape[1],max(15,int(.70*X.shape[1])),replace=False))
        tree=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=40 if depth==3 else 55,random_state=k+seed)
        tree.fit(X[rows][:,cols],direction[rows],sample_weight=wt[rows])
        leaf=tree.apply(X[:,cols]);leafq=tree.apply(V[:,cols])
        updates=np.zeros((tree.tree_.node_count,3))
        for j in np.unique(leaf[rows]):
            idx=rows[leaf[rows]==j]
            a=wt[idx,None]
            u=-(a*g[idx]).sum(0)/((a*h[idx]).sum(0)+pen)
            updates[j]=np.clip(u,[-.6,-.6,-.28],[.6,.6,.28])*.075
        U+=updates[leaf];Q+=updates[leafq]
        U[:,2]=np.clip(U[:,2],-2.,1.8);Q[:,2]=np.clip(Q[:,2],-2.,1.8)
        if k+1 in [50,100,180]:
            p0=expit(Q[:,0]);mu=Q[:,1];sd=np.exp(Q[:,2])
            f=ndtr((trans(GRID[1:]+.05,kind)[None,:]-mu[:,None])/sd[:,None])
            # A second variant blends zero-gate with existing gate probability,
            # preserving the regularized estimates for small sample size.
            for lab,p00 in [('joint',p0),('gatepool',.65*p0+.35*np.clip(D[:,14],.001,.999))]:
                snapshots[f'{kind}_depth{depth}_focus{focus}_{lab}_{k+1}']=median(np.c_[p00,p00[:,None]+(1-p00[:,None])*f])
    return snapshots
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv)
    z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz');assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);A,B=z['A'],z['B']
    X,V=design(tr,q,C,D,M,Mq,H,Hq,F,Fq,A,B)
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    out={}
    for kind,depth,focus in [('raw',2,0),('raw',3,0),('asinh',2,0),('raw',3,1)]:
        out.update(fit(X,V,C,D,tr.discount.to_numpy(),kind,depth,focus))
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p102_work/jointtree_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*v)).mean(),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
