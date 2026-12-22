"""P99 targeted extension: city-specific rotated elliptical latent price-pressure field,
with shared and seller-regime-specific amplitudes. Fit Tobit on all positive (incl .3).
"""
from geo_tobit import *
def fit_field(X,V,y,tr,q,coords,kind,K,penalty,lam=.025):
    a,b,ix,iq,nc=coords;i=y>0;Y=transform(y[i],kind);c=y[i]<=.3;A=X[i];u=a[i];g=ix[i]
    # use a distinct amplitude for dealer / firm, and for missing mileage as a small interaction.
    def profile(t):
        return np.column_stack([np.ones(len(t)),t.seller_type.eq('dealer').to_numpy(float),t.price_firm.to_numpy(float),t.km.isna().to_numpy(float)])
    F=profile(tr)[i];Fq=profile(q)
    n=A.shape[1];jj=[0,1,2,3,5,7,8,9,10,11,12,13];h=A[:,jj];hq=V[:,jj];k=h.shape[1];pen=np.ones(n);pen[0]=.005;pg=np.ones(k);pg[0]=.02
    th=transform(.35,kind)
    # amp, dealer amp, firm amp, missing amp, center x/y, log sx/sy, angle.
    def calc(w,A,u,g,F):
        beta=w[:n];gamma=w[n:n+k];j=w[n+k:].reshape(nc,K,9);P=j[g]
        mu=P[:,:,4:6];ls=np.clip(P[:,:,6:8],-1.7,1.3);angle=P[:,:,8];cs=np.cos(angle);sn=np.sin(angle)
        dx=u[:,None,0]-mu[:,:,0];dy=u[:,None,1]-mu[:,:,1]
        rx=cs*dx+sn*dy;ry=-sn*dx+cs*dy
        d=np.stack([rx,ry],axis=2)/np.exp(ls);z=np.exp(-.5*(d*d).sum(2));amp=(P[:,:,:4]*F[:,None,:]).sum(2)
        return A@beta+(amp*z).sum(1),gamma,j,P,d,z,amp,ls,cs,sn,rx,ry
    def fun(w):
        mu,gamma,j,P,d,z,amp,ls,cs,sn,rx,ry=calc(w,A,u,g,F)
        raw=h@gamma;sd=np.exp(np.clip(raw,-2.5,2.5));e=(Y-mu)/sd;t=(th-mu)/sd
        lc=log_ndtr(t);mills=np.exp(np.clip(-.5*t*t-.5*np.log(2*np.pi)-lc,-40,35))
        L=np.where(c,-lc,np.log(sd)+.5*e**2+.5*np.log(2*np.pi));m=np.where(c,mills/sd,-e/sd);s=np.where(c,t*mills,1-e*e)*((raw>-2.5)&(raw<2.5))
        dP=np.zeros_like(P);dP[:,:,:4]=z[:,:,None]*F[:,None,:]
        sx=np.exp(ls[:,:,0]);sy=np.exp(ls[:,:,1])
        dP[:,:,4]=amp*z*(d[:,:,0]*cs/sx-d[:,:,1]*sn/sy)
        dP[:,:,5]=amp*z*(d[:,:,0]*sn/sx+d[:,:,1]*cs/sy)
        dP[:,:,6:8]=amp[:,:,None]*z[:,:,None]*d*d*((P[:,:,6:8]>-1.7)&(P[:,:,6:8]<1.3))
        dP[:,:,8]=amp*z*(-d[:,:,0]*ry/sx+d[:,:,1]*rx/sy)
        dj=np.zeros_like(j);np.add.at(dj,g,dP*m[:,None,None]/len(Y))
        j0=np.zeros_like(j);j0[:,:,6:8]=np.log(.75);delta=j-j0
        pj=np.array([.3,.9,.9,.9,.08,.08,.12,.12,.1])
        return L.mean()+lam*(pen@w[:n]**2)+.08*(pg@gamma**2)+penalty*np.sum(pj*delta**2)/nc,np.r_[A.T@m/len(Y)+2*lam*pen*w[:n],h.T@s/len(Y)+.16*pg*gamma,(dj+2*penalty*pj*delta/nc).ravel()]
    rng=np.random.default_rng(99);fits=[]
    for rep in range(2):
        v=np.zeros(n+k+nc*K*9);v[0]=np.median(Y);v[n]=np.log(max(.25,np.std(Y)))
        j=v[n+k:].reshape(nc,K,9);j[:,:,6:8]=np.log(.75)
        if rep==0:
            j[:,:,0]=.3
            if K>=2:j[:,1,4:6]=[.8,-.5];j[:,1,0]=-.25
            if K>=3:j[:,2,4:6]=[-.7,.8];j[:,2,0]=.2
        else:j[:,:,0]=rng.normal(0,.4,(nc,K));j[:,:,4:6]=rng.normal(0,.6,(nc,K,2))
        opt=minimize(fun,v,jac=True,method='L-BFGS-B',options={'maxiter':320,'ftol':1e-9});fits.append(opt)
    opt=min(fits,key=lambda o:o.fun);mu,gamma,*_=calc(opt.x,V,b,iq,Fq);sd=np.exp(np.clip(hq@gamma,-2.5,2.5))
    return ndtr((transform(GRID[1:]+.05,kind)[None,:]-mu[:,None])/sd[:,None])
def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv];N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    y=tr.discount.to_numpy();yy=q.discount.to_numpy();out={};coords=geom(tr,q)
    X,V,A,B,AA,BB,sa,sb=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich')
    X,V=positive_design(A,B)
    p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
    for kind,K,reg in [('raw',2,.02),('raw',3,.02),('raw',2,.008),('asinh',2,.02)]:
        F=fit_field(X,V,y,tr,q,coords,kind,K,reg)
        key=f'{kind}_{K}_{reg}';out[key]=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
    r=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(r.id,q.id)
    o=pd.DataFrame(dict(idx=iv,fold=f,y=yy,P98=r.P98.to_numpy(),**out));o.to_csv(ROOT/f'p99_work/geofield_{s}_{f}.csv',index=False)
    print(s,f,'best',sorted((abs(yy-(.75*r.P98+.25*v)).mean(),k) for k,v in out.items())[:4],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
