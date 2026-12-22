"""Nonlinear spatial latent severity: learn a flexible ellipse per city in censored
continuous outcome model, not geometry of the mixture of zero + positive."""
from tobit import *
from hotspot import geom
from scipy.special import log_ndtr,ndtr
def fit_bump(X,V,y,tr,q,coords,kind,K,lam):
    a,b,ix,iq,nc=coords;i=y>0;Y=transform(y[i],kind);c=y[i]<=.3;A=X[i];u=a[i];g=ix[i]
    n=A.shape[1];jj=[0,1,2,3,5,7,8,9,10,11,12,13];h=A[:,jj];hq=V[:,jj];k=h.shape[1];pen=np.ones(n);pen[0]=.005;pg=np.ones(k);pg[0]=.02
    th=transform(.35,kind)
    def calc(w,A,u,g):
        beta=w[:n];gamma=w[n:n+k];j=w[n+k:].reshape(nc,K,5);P=j[g]
        mu=P[:,:,1:3];ls=np.clip(P[:,:,3:5],-1.8,1.4);d=(u[:,None,:]-mu)/np.exp(ls)
        z=np.exp(-.5*(d*d).sum(2));amp=P[:,:,0]
        return A@beta+(amp*z).sum(1),gamma,j,P,d,z,amp,ls
    def fun(w):
        mu,gamma,j,P,d,z,amp,ls=calc(w,A,u,g);raw=h@gamma;sd=np.exp(np.clip(raw,-2.5,2.5));e=(Y-mu)/sd;t=(th-mu)/sd
        logcdf=log_ndtr(t);mills=np.exp(np.clip(-.5*t*t-.5*np.log(2*np.pi)-logcdf,-40,35))
        L=np.where(c,-logcdf,np.log(sd)+.5*e**2+.5*np.log(2*np.pi));m=np.where(c,mills/sd,-e/sd);s=np.where(c,t*mills,1-e**2)*((raw>-2.5)&(raw<2.5))
        dP=np.zeros_like(P);dP[:,:,0]=z;dP[:,:,1:3]=amp[:,:,None]*z[:,:,None]*d/np.exp(ls)
        dP[:,:,3:5]=amp[:,:,None]*z[:,:,None]*d*d*((P[:,:,3:5]>-1.8)&(P[:,:,3:5]<1.4))
        dj=np.zeros_like(j);np.add.at(dj,g,dP*m[:,None,None]/len(Y))
        j0=np.zeros_like(j);j0[:,:,3:5]=np.log(.75);delta=j-j0;pj=np.array([.4,.08,.08,.12,.12])
        reg=.02
        return L.mean()+lam*(pen@w[:n]**2)+.08*(pg@gamma**2)+reg*np.sum(pj*delta**2)/nc,np.r_[A.T@m/len(Y)+2*lam*pen*w[:n],h.T@s/len(Y)+.16*pg*gamma,(dj+2*reg*pj*delta/nc).ravel()]
    rng=np.random.default_rng(99);fits=[]
    for rep in range(2):
        v=np.zeros(n+k+nc*K*5);v[0]=np.median(Y);v[n]=np.log(max(.25,np.std(Y)))
        j=v[n+k:].reshape(nc,K,5);j[:,:,3:5]=np.log(.75)
        if rep==0:
            j[:,:,0]=.25
            if K==2:j[:,1,1:3]=[.7,-.5];j[:,1,0]=-.2
        else:j[:,:,0]=rng.normal(0,.3,(nc,K));j[:,:,1:3]=rng.normal(0,.4,(nc,K,2))
        fit=minimize(fun,v,jac=True,method='L-BFGS-B',options={'maxiter':350,'ftol':1e-9});fits.append(fit)
    opt=min(fits,key=lambda o:o.fun);mu,gamma,*_=calc(opt.x,V,b,iq);sd=np.exp(np.clip(hq@gamma,-2.5,2.5))
    return ndtr((transform(GRID[1:]+.05,kind)[None,:]-mu[:,None])/sd[:,None])
def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv];N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    y=tr.discount.to_numpy();yy=q.discount.to_numpy();out={};coords=geom(tr,q)
    for name in ['raw','rich']:
        X,V,A,B,AA,BB,sa,sb=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,name)
        # use compact positive design: the newly fitted nonlinear field replaces fixed city radial bases
        X,V=positive_design(A,B)
        p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
        for kind in ['raw','asinh']:
            for K in [1,2]:
                for lam in [.025,.065]:
                    F=fit_bump(X,V,y,tr,q,coords,kind,K,lam)
                    key=f'{name}_{kind}_{K}_{lam}';out[key]=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
    r=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(r.id,q.id)
    o=pd.DataFrame(dict(idx=iv,fold=f,y=yy,P98=r.P98.to_numpy(),**out));o.to_csv(ROOT/f'p99_work/geotobit_{s}_{f}.csv',index=False)
    print(s,f,'best',sorted((abs(yy-(.75*r.P98+.25*v)).mean(),k) for k,v in out.items())[:3],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
