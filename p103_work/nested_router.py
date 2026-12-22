"""P103 strict label-nested raw expert comparison.
All predictors are rebuilt in each inner reference, using only raw official
covariates; neither P100 nor legacy supervised features enter the learned gate.
The transfer to archived P100 is exploratory (not an exact nested P100).
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from calibration import GRID,median
from scipy.special import expit,log_ndtr,ndtr,logsumexp
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import RBFSampler
from market_graph import graph
CUT=np.array([0.,.3,.6,1.,1.5,2.,3.,4.,5.,6.,8.,10.,12.,15.,18.,22.,28.,36.,45.])
def features(tr,q):
    a,b,ca,cb=raw_design(tr,q);_,_,ga,gb,xy,xq=geo_basis(tr,q)
    u=graph(tr,tr);v=graph(tr,q)
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
    A=im.fit_transform(np.c_[a,ga,u]);B=im.transform(np.c_[b,gb,v]);sc=StandardScaler().fit(A)
    A=np.clip(sc.transform(A),-5,5);B=np.clip(sc.transform(B),-5,5)
    centers=np.array([(i,j) for i in [-1.5,-.75,0,.75,1.5] for j in [-1.5,-.75,0,.75,1.5]])
    def sp(d,co,cities):
        dist=cdist(co,centers,'sqeuclidean');z=np.c_[co,np.exp(-dist/.8),np.exp(-dist/2.5)]
        return np.concatenate([z*(d.city.to_numpy()==c)[:,None] for c in cities],axis=1)
    cities=sorted(tr.city.unique())
    g=sp(tr,xy,cities);h=sp(q,xq,cities)
    z=np.c_[np.ones(len(A)),A,ca*.7,g*.7];w=np.c_[np.ones(len(B)),B,cb*.7,h*.7]
    # raw tree matrix excludes high-dimensional spatial expansions, retains
    # continuous city-relative coordinates and original categorical indicators.
    return z,w,np.c_[A,ca,xy],np.c_[B,cb,xq],A,B
def censored(X,V,y,kind,wt):
    transform=lambda a: a/5 if kind=='raw' else np.arcsinh(a/4)
    p0=LogisticRegression(C=.12,max_iter=250).fit(X,y==0,sample_weight=wt).predict_proba(V)[:,1]
    j=y>0;A=X[j];z=transform(y[j]);c=y[j]<=.3;th=transform(.35);n=A.shape[1]
    h=A[:,:15];hq=V[:,:15];m=h.shape[1]
    W=wt[j];W=W/W.sum();pen=np.ones(n);pen[0]=.01
    def fun(w):
        mu=A@w[:n];raw=h@w[n:];sd=np.exp(np.clip(raw,-2.5,2.5));e=(z-mu)/sd;t=(th-mu)/sd;lc=log_ndtr(t)
        mills=np.exp(np.clip(-.5*t*t-.5*np.log(2*np.pi)-lc,-40,35));l=np.where(c,-lc,np.log(sd)+.5*e**2)
        gm=W*np.where(c,mills/sd,-e/sd);gs=W*np.where(c,t*mills,1-e*e)*((raw>-2.5)&(raw<2.5))
        k=.025;return W@l+k*(pen@w[:n]**2)+.08*np.sum(w[n:]**2),np.r_[A.T@gm+2*k*pen*w[:n],h.T@gs+.16*w[n:]]
    w=np.zeros(n+m);w[0]=np.median(z);w[n]=np.log(max(.3,np.std(z)))
    fit=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':200,'ftol':1e-8})
    mu=V@fit.x[:n];sd=np.exp(np.clip(hq@fit.x[n:],-2.5,2.5))
    F=ndtr((transform(CUT[1:]+.05)[None,:]-mu[:,None])/sd[:,None])
    return np.c_[p0,p0[:,None]+(1-p0[:,None])*F]
def fit_suite(tr,q):
    X,V,A,B,Z,W=features(tr,q);y=tr.discount.to_numpy();wt=np.ones(len(tr));Y=(y[:,None]<=CUT).astype(float)
    Fs=[]
    for k in ['raw','asinh']:
        Fs.append(censored(X,V,y,k,wt))
    # strong extra weighted specialist for difficult observations
    hard=(2019-tr.reg_year>=12)|tr.km.isna()
    Fs.append(censored(X,V,y,'raw',np.where(hard,2.5,1.)))
    # multi-output probability forest (Brier criterion).
    forest=ExtraTreesRegressor(n_estimators=90,max_depth=9,min_samples_leaf=22,max_features=.8,n_jobs=1,random_state=103).fit(A,Y)
    Fs.append(np.clip(forest.predict(B),0,1))
    # smooth nonparametric multiclass CDF on shared random Fourier basis.
    rf=RBFSampler(gamma=.025,n_components=240,random_state=103).fit(Z[:,:65])
    a=np.c_[X,rf.transform(Z[:,:65])*2];b=np.c_[V,rf.transform(W[:,:65])*2]
    Fs.append(np.clip(Ridge(alpha=22).fit(a,Y).predict(b),0,1))
    # compact stacked ordinal learner: monotonic in cutoff.
    cols=np.r_[0:min(45,Z.shape[1]),min(80,Z.shape[1]):min(95,Z.shape[1])]
    def ext(x):
        c=np.tile(CUT,len(x))
        return np.c_[np.repeat(x[:,cols],len(CUT),axis=0),c,np.log1p(c)]
    model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=13,min_samples_leaf=65,l2_regularization=12,learning_rate=.065,monotonic_cst=[0]*len(cols)+[1,1],random_state=103).fit(ext(Z),Y.ravel())
    Fs.append(model.predict_proba(ext(W))[:,1].reshape(len(W),len(CUT)))
    F=np.maximum.accumulate(np.array(Fs).transpose(1,0,2),axis=2)
    return F
def med(f):
    f=np.maximum.accumulate(f,axis=1)
    return np.array([0 if r[0]>=.5 else .3 if r[1]>=.5 else np.interp(.5,r[1:],CUT[1:]) for r in f])
def gate_design(d,F):
    p=np.stack([med(F[:,k]) for k in range(F.shape[1])],axis=1);m=med(F.mean(1))
    g=np.c_[d.price_firm,d.seller_type.eq('dealer'),d.km.isna(),2019-d.reg_year,normalize(d),np.log1p(d.km),d.engine_l,d.first_owner,d.n_photos,np.log1p(d.desc_length),p,np.std(p,axis=1),np.ptp(p,axis=1),m,F[:,:,0],F[:,:,1],F[:,:,8]]
    return g,p,m
def risks(tr,q,Fi,Fq):
    y=tr.discount.to_numpy();A,P,p=gate_design(tr,Fi);B,Q,pq=gate_design(q,Fq)
    im=SimpleImputer(strategy='median',keep_empty_features=True);a=im.fit_transform(A);b=im.transform(B);sc=StandardScaler().fit(a);a=np.c_[np.ones(len(a)),np.clip(sc.transform(a),-4,4)];b=np.c_[np.ones(len(b)),np.clip(sc.transform(b),-4,4)]
    # train proper CDF mixture weights with emphasis around the median;
    # never train gate on outer queries. Simple regularized linear softmax gate.
    K=Fi.shape[1];target=(y[:,None]<=CUT).astype(float);base=Fi.mean(1);wt=.25+1.5*np.exp(-4*abs(base-.5));wt/=wt.sum()
    out={'raw_pool':pq}
    for lam in [.025,.10]:
        def logits(w,A):
            logits=A@w.reshape(a.shape[1],K);return np.exp(logits-logsumexp(logits,axis=1)[:,None])
        def fun(w):
            pi=logits(w,a);F=np.einsum('nk,nkt->nt',pi,Fi);F=np.clip(F,1e-5,1-1e-5)
            loss=-np.sum(wt*(target*np.log(F)+(1-target)*np.log1p(-F)))+lam*np.sum(w*w)
            gg=np.einsum('nt,nkt->nk',wt*(F-target)/(F*(1-F)),Fi);d=pi*(gg-(gg*pi).sum(1)[:,None])
            return loss,(a.T@d).ravel()+2*lam*w
        opt=minimize(fun,np.zeros(a.shape[1]*K),jac=True,method='L-BFGS-B',options={'maxiter':150})
        fq=np.einsum('nk,nkt->nt',logits(opt.x,b),Fq)
        out['mixture_'+str(lam)]=med(fq)
    # Direct risk routing: choose action only when predicted absolute-loss
    # improvement exceeds regularized movement cost.
    options=np.c_[p,P,.5*p[:,None]+.5*P];Qopt=np.c_[pq,Q,.5*pq[:,None]+.5*Q]
    for lam in [80.,250.]:
        scores=[]
        for k in range(1,options.shape[1]):
            delta=options[:,k]-p;gain=abs(y-p)-abs(y-options[:,k]);target=gain/np.maximum(abs(delta),.1)
            w=np.minimum(abs(delta),4.)+.15
            mdl=Ridge(alpha=lam).fit(a,target,sample_weight=w);scores.append(mdl.predict(b))
        score=np.c_[np.zeros(len(q)),np.column_stack(scores)]
        for pen in [.0,.10,.2]:
            gain=(score-pen)*abs(Qopt-pq[:,None]);gain[:,0]=0
            out[f'risk_{lam}_{pen}']=Qopt[np.arange(len(q)),gain.argmax(1)]
    return out
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    z=np.load(ROOT/f'artifacts/research/campagne_p83_quater_reprise/fold_{s}_{f}.npz');it=np.sort(z['train_idx']);iv=z['idx'];tr=d.iloc[it];q=d.iloc[iv]
    Fi=np.empty((len(tr),6,len(CUT)));seen=np.zeros(len(tr),bool)
    for a,b in GroupKFold(3).split(tr,groups=tr.seller_id):
        assert not set(tr.iloc[a].seller_id)&set(tr.iloc[b].seller_id)
        Fi[b]=fit_suite(tr.iloc[a],tr.iloc[b]);seen[b]=True
    assert seen.all()
    Fq=fit_suite(tr,q)
    np.savez_compressed(ROOT/f'p103_work/nested_cdf_{s}_{f}.npz',it=it,iv=iv,Fi=Fi,Fq=Fq)
    out=risks(tr,q,Fi,Fq)
    experts={f'expert_{k}':med(Fq[:,k]) for k in range(Fq.shape[1])}
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    p=ref.P100.to_numpy();p0=out['raw_pool']
    # Transfer the learned *change relative to raw pool*; this is exploratory,
    # not fully nested P100, so include fixed blends with raw pool as controls.
    transferred={k+'_transfer':np.maximum(0,p+(v-p0)) for k,v in out.items() if k!='raw_pool'}
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=p,**experts,**out,**transferred));res.to_csv(ROOT/f'p103_work/nested_{s}_{f}.csv',index=False)
    y=q.discount.to_numpy()
    print(s,f,'raw',round(abs(y-p0).mean(),5),'best gate',sorted((abs(y-v).mean(),k) for k,v in out.items())[:4],'transfer',sorted((abs(y-(.75*p+.25*v)).mean(),k) for k,v in transferred.items())[:3],round(time.time()-t,1),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)];jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p103_work/nested_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
