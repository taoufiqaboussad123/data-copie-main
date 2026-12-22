"""P100: multiscale, city-specific Gaussian-process approximation with censored
severity, hierarchical interactions and conditional scale. Each outer query
is excluded from training. Candidate definitions fixed in CONFIGS.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from tobit import *
from hotspot import geom
from calibrate_hedonic import get_hed,compact
from scipy.linalg import solve_triangular

# spatial amplitudes are partially pooled, not fit independent small city/regime models.
CONFIGS={
    'gp_coarse':(.9,.035,.025,False,False,1.,'raw'),
    'gp_multiscale':(.60,.025,.025,False,False,1.,'raw'),
    'gp_flexible':(.40,.012,.025,False,False,1.,'raw'),
    'gp_hetero':(.60,.020,.025,True,False,1.,'raw'),
    'gp_hedonic':(.60,.020,.025,True,True,1.,'raw'),
    'gp_private':(.55,.015,.025,True,True,3.,'raw'),
    'gp_asinh':(.60,.020,.025,True,True,1.,'asinh'),
    'gp_weak_base':(.60,.020,.008,True,True,1.,'raw'),
}
def rbfs(a,b,length):
    z=np.array([(x,y) for x in np.linspace(-2.2,2.2,6) for y in np.linspace(-2.2,2.2,6)])
    # whiten features so ridge induces a stationary GP prior, not arbitrary
    # independent overlapping bump amplitudes.
    out=[];oq=[]
    for h,w in [(length,1.),(length*2,.75)]:
        K=np.exp(-cdist(z,z,'sqeuclidean')/(2*h*h));L=np.linalg.cholesky(K+1e-5*np.eye(len(z)))
        def feat(u):return w*solve_triangular(L,np.exp(-cdist(z,u,'sqeuclidean')/(2*h*h)),lower=True).T
        out.append(feat(a));oq.append(feat(b))
    return np.column_stack(out),np.column_stack(oq)
def blocks(tr,q,length):
    a,b,i,j,n=geom(tr,q);u,v=rbfs(a,b,length)
    # separate shared shape (across cities), city effect and city-by-regime deviations
    def profiles(d):
        firm=d.price_firm.eq(1).to_numpy(float); dealer=d.seller_type.eq('dealer').to_numpy(float);missing=d.km.isna().to_numpy(float)
        return np.column_stack([np.ones(len(d)),.65*dealer,.65*firm,.8*missing,.6*dealer*missing])
    f=profiles(tr);g=profiles(q);p=[];r=[]
    # sparse city columns reduce memory/time and keep interaction coefficients regularized.
    from scipy.sparse import csr_matrix,hstack
    for k in range(n):
        for l in range(f.shape[1]):
            p.append(csr_matrix(u*(i==k)[:,None]*f[:,l,None]))
            r.append(csr_matrix(v*(j==k)[:,None]*g[:,l,None]))
    return hstack(p,format='csr'),hstack(r,format='csr'),u,v

def fit(tr,q,X,V,H,Hq,p0,config):
    length,lamsp,lam,hetero,hed,private,kind=config
    y=tr.discount.to_numpy();i=y>0;Y=transform(y[i],kind);c=y[i]<=.3;th=transform(.35,kind)
    S,Sq,u,v=blocks(tr,q,length)
    if hed:
        im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);h=im.fit_transform(H);hq=im.transform(Hq)
        sc=StandardScaler().fit(h);X=np.c_[X,np.clip(sc.transform(h),-4,4)*.65];V=np.c_[V,np.clip(sc.transform(hq),-4,4)*.65]
    # local nonlinear response to existing economic covariates across seller types
    p=tr.seller_type.eq('private').to_numpy(float)*(1-tr.price_firm.to_numpy(float));pq=q.seller_type.eq('private').to_numpy(float)*(1-q.price_firm.to_numpy(float))
    X=np.c_[X,u*.6,X[:,1:16]*p[:,None]*.65];V=np.c_[V,v*.6,V[:,1:16]*pq[:,None]*.65]
    h=X[:,[0,1,2,3,5,7,8,9,10,11,12,13]];hq=V[:,[0,1,2,3,5,7,8,9,10,11,12,13]]
    if hetero:h=np.c_[h,u*.5];hq=np.c_[hq,v*.5]
    A=X[i];R=S[i];h=h[i];n=A.shape[1];ns=R.shape[1];k=h.shape[1]
    # scale field shared across groups, city-specific. shrink strongly.
    if hetero:
        # first regime block for each city. GP basis contains 72 features.
        cols=np.concatenate([np.arange(c0*5*72,c0*5*72+72) for c0 in range(10)])
        T=R[:,cols];Tq=Sq[:,cols]
    wt=1+(private-1)*p[i];wt/=wt.sum()
    penalty=np.ones(n);penalty[0]=.005;penh=np.ones(k);penh[0]=.02
    # regularization per city: prior covariance equivalent to effective city sample count.
    reg=lamsp/10
    size=n+ns+k+(T.shape[1] if hetero else 0)
    def fun(w):
        beta=w[:n];sp=w[n:n+ns];gamma=w[n+ns:n+ns+k];gs=w[n+ns+k:]
        mu=A@beta+R@sp
        raw=h@gamma+(T@gs if hetero else 0)
        sd=np.exp(np.clip(raw,-2.5,2.5));e=(Y-mu)/sd;t=(th-mu)/sd
        lc=log_ndtr(t);mills=np.exp(np.clip(-.5*t*t-.5*np.log(2*np.pi)-lc,-40,35))
        L=np.where(c,-lc,np.log(sd)+.5*e**2+.5*np.log(2*np.pi))
        m=wt*np.where(c,mills/sd,-e/sd);s=wt*np.where(c,t*mills,1-e*e)*((raw>-2.5)&(raw<2.5))
        loss=wt@L+lam*(penalty@beta**2)+reg*(sp@sp)+.065*(penh@gamma**2)
        grad=[A.T@m+2*lam*penalty*beta,R.T@m+2*reg*sp,h.T@s+.13*penh*gamma]
        if hetero:
            loss+=.006*(gs@gs);grad.append(T.T@s+.012*gs)
        return loss,np.concatenate(grad)
    w0=np.zeros(size);w0[0]=np.median(Y);w0[n+ns]=np.log(max(.2,np.std(Y)))
    o=minimize(fun,w0,jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9,'gtol':1e-5})
    w=o.x;mu=V@w[:n]+Sq@w[n:n+ns];raw=hq@w[n+ns:n+ns+k]+(Tq@w[n+ns+k:] if hetero else 0)
    sd=np.exp(np.clip(raw,-2.5,2.5))
    F=ndtr((transform(GRID[1:]+.05,kind)[None,:]-mu[:,None])/sd[:,None])
    pred=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
    return pred,{'converged':bool(o.success),'nit':int(o.nit),'objective':float(o.fun)}
def experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,names=None):
    y=tr.discount.to_numpy()
    _,_,A,B,AA,BB,*_=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich')
    X,V=positive_design(A,B)
    p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
    E=compact(H,M);Eq=compact(Hq,Mq)
    out={};diag={}
    for name in (names or CONFIGS):
        out[name],diag[name]=fit(tr,q,X,V,E,Eq,p0,CONFIGS[name])
    return out,diag

def run(job):
    import json,time
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    ref=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    out,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq)
    a=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P99=ref.P99.to_numpy(),**out))
    a.to_csv(ROOT/f'p100_work/spatial_{s}_{f}.csv',index=False)
    (ROOT/f'p100_work/spatial_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),sorted((abs(a.y-(.7*a.P99+.3*v)).mean(),k) for k,v in out.items()),flush=True)
if __name__=='__main__':
    import argparse
    arg=argparse.ArgumentParser();arg.add_argument('--pilot',action='store_true');a=arg.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    if a.pilot:jobs=jobs[:2]
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,jobs))
