"""P99 censored response: same latent continuous severity generates both 0.3 and tail.
Zero occurrence is modeled separately. Spatial field acts on the continuous latent severity.
"""
from structural import *
from scipy.special import log_ndtr,ndtr
from sklearn.linear_model import LogisticRegression
def transform(z,k):
    if k=='raw':return z/5
    if k=='asinh':return np.arcsinh(z/4)
    if k=='sqrt':return np.sign(z)*np.sqrt(abs(z))
    if k=='log1p':return np.log1p(np.maximum(0,z))
    return np.log(np.maximum(z,1e-5))
def matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,kind):
    X,V,A,B,xy,xq=design(tr,q,C,D,M,Mq,N,Nq,G,Gq,kind)
    # Compact spatial basis, adaptive radial bumps on city units.
    ct=tr.city.to_numpy();cq=q.city.to_numpy();a=[];b=[]
    for c in sorted(set(ct)):
        i=ct==c;j=cq==c
        def base(t):
            r=(t*t).sum(1)
            return np.column_stack([t,r,t[:,0]*t[:,1],t[:,0]**2,t[:,1]**2,*[np.exp(-(t*t).sum(1)/(2*h*h)) for h in [.45,.8,1.4]],*[np.exp(-cdist(t,np.array([[-.7,0],[.7,0],[0,-.7],[0,.7]]),'sqeuclidean')[:,i]/1.2) for i in range(4)]])
        W=base(xy[i]);Z=base(xq[j]);u=np.zeros((len(tr),W.shape[1]));v=np.zeros((len(q),W.shape[1]));u[i]=W;v[j]=Z;a.append(u);b.append(v)
    # use all raw core components, separate smaller spatial term
    A0,B0=positive_design(X,V);a=np.column_stack(a);b=np.column_stack(b)
    return np.c_[A0,a*.8],np.c_[B0,b*.8],X,V,A,B,a,b
def cdf(X,V,A,B,y,kind,lam,empir=False,weighted=False):
    i=y>0;z=transform(y[i],kind);c=y[i]<=.3
    U=X[i];n=X.shape[1]
    jj=[0,1,2,3,5,7,8,9,10,11,12,13];H=X[:,jj];J=V[:,jj];h=H[i];g=np.ones(h.shape[1]);g[0]=.02
    wt=np.where(X[i,7]>0,2.0,1.) if weighted else np.ones(i.sum());wt/=wt.mean()
    pen=np.ones(n);pen[0]=.01
    th=transform(.35,kind)
    def fun(w):
        mu=U@w[:n];raw=h@w[n:];sd=np.exp(np.clip(raw,-2.5,2.5));e=(z-mu)/sd;a=(th-mu)/sd
        logcdf=log_ndtr(a);mills=np.exp(np.clip(-.5*a*a-.5*np.log(2*np.pi)-logcdf,-40,35))
        L=np.where(c,-logcdf,np.log(sd)+.5*e**2+.5*np.log(2*np.pi))
        m=np.where(c,mills/sd,-e/sd)
        s=np.where(c,a*mills,1-e**2)*((raw>-2.5)&(raw<2.5))
        return np.mean(wt*L)+lam*(pen@w[:n]**2)+.08*(g@w[n:]**2),np.r_[U.T@(wt*m)/len(z)+2*lam*pen*w[:n],h.T@(wt*s)/len(z)+.16*g*w[n:]]
    b=np.zeros(n+h.shape[1]);b[0]=np.median(z);b[n]=np.log(max(.2,np.std(z)));opt=minimize(fun,b,jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-10})
    mu=V@opt.x[:n];scale=np.exp(np.clip(J@opt.x[n:],-2.5,2.5))
    if empir:
        # Fit a monotone nonparametric distribution of standardized errors, use
        # expected truncated-normal ranks for censored examples rather than pretending they are exact.
        a=(th-U@opt.x[:n])/np.exp(np.clip(h@opt.x[n:],-2.5,2.5))
        r=(z-U@opt.x[:n])/np.exp(np.clip(h@opt.x[n:],-2.5,2.5));t=ndtr(a[c])[:,None]*np.linspace(.05,.95,10)[None,:]
        r=np.sort(np.r_[np.repeat(r[~c],10),ndtri(np.clip(t,.00001,.99999)).ravel()])
        F=np.interp((transform(GRID[1:]+.05,kind)[None,:]-mu[:,None])/scale[:,None],r,(np.arange(len(r))+.5)/len(r))
    else:F=ndtr((transform(GRID[1:]+.05,kind)[None,:]-mu[:,None])/scale[:,None])
    return F
def run_tobit(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv];N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    y=tr.discount.to_numpy();yy=q.discount.to_numpy();out={}
    for name in ['raw','rich']:
        X,V,A,B,AA,BB,sa,sb=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,name)
        p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
        for kind in ['raw','asinh','sqrt','log1p']:
            for lam in [.025,.10]:
                F=cdf(X,V,A,B,y,kind,lam)
                key=f'{name}_{kind}_{lam}'
                out[key]=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
                out['low_'+key]=p0+(1-p0)*F[:,0]
            F=cdf(X,V,A,B,y,kind,.045,empir=True)
            key=f'{name}_{kind}_emp'
            out[key]=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
    r=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(r.id,q.id)
    o=pd.DataFrame(dict(idx=iv,fold=f,y=yy,P98=r.P98.to_numpy(),**out));o.to_csv(ROOT/f'p99_work/tobit_{s}_{f}.csv',index=False)
    print(s,f,'best',sorted((abs(yy-(.75*r.P98+.25*v)).mean(),k) for k,v in out.items() if not k.startswith('low'))[:4],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run_tobit,[(s,f) for s in SEEDS for f in range(1,6)]))
