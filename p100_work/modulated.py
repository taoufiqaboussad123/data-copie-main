"""Spatial field with socioeconomic modulation, group-specific scale, learned
rotation and shared latent shape. Censored positive likelihood.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from geo_tobit import *
from calibrate_hedonic import get_hed,compact
from tobit import matrix

CONFIGS={
 'field_econ':(3,.020,1.,False,False,'raw'),
 'field_private':(3,.020,3.,False,False,'raw'),
 'field_econ_hetero':(3,.020,1.,True,False,'raw'),
 'field_hedonic':(3,.020,1.,True,True,'raw'),
 'field_four':(4,.018,1.,True,True,'raw'),
 'field_robust':(3,.020,1.,True,True,'asinh'),
}
def fit_field2(X,V,y,tr,q,coords,H,Hq,config,maxiter=350):
    K,penalty,private,hetero,hed,kind=config
    a,b,ix,iq,nc=coords;i=y>0;Y=transform(y[i],kind);c=y[i]<=.3;th=transform(.35,kind)
    if hed:
        im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);h=im.fit_transform(H);hq=im.transform(Hq);sc=StandardScaler().fit(h)
        X=np.c_[X,np.clip(sc.transform(h),-4,4)*.65];V=np.c_[V,np.clip(sc.transform(hq),-4,4)*.65]
    def profile(t):
        age=(2019-t.reg_year.to_numpy(float)-10)/8;km=np.log1p(t.km.to_numpy(float));km=np.nan_to_num((km-10.5)/2,nan=0);lp=(normalize(t)-11)/1.0
        dealer=t.seller_type.eq('dealer').to_numpy(float);firm=t.price_firm.to_numpy(float);missing=t.km.isna().to_numpy(float)
        return np.column_stack([np.ones(len(t)),dealer,firm,missing,np.clip(age,-2,2)*.7,np.clip(km,-2,2)*.65,np.clip(lp,-2,2)*.7, (1-dealer)*(1-firm)*np.clip(age,-2,2)*.6])
    F=profile(tr)[i];Fq=profile(q);n=X.shape[1];nf=F.shape[1];A=X[i];u=a[i];g=ix[i]
    jj=[0,1,2,3,5,7,8,9,10,11,12,13];h=A[:,jj];hq=V[:,jj];k=h.shape[1];pen=np.ones(n);pen[0]=.005;pg=np.ones(k);pg[0]=.02
    # amplitude nf, scale amp 1, then center x/y, log widths, angle.
    off=nf+1;Pdim=off+5
    wt=1+(private-1)*(1-F[:,1])*(1-F[:,2]);wt/=wt.sum()
    def calc(w,A,u,g,F,h):
        beta=w[:n];gamma=w[n:n+k];j=w[n+k:].reshape(nc,K,Pdim);P=j[g]
        pos=P[:,:,off:off+2];ls=np.clip(P[:,:,off+2:off+4],-1.7,1.3);angle=P[:,:,-1];cs=np.cos(angle);sn=np.sin(angle)
        dx=u[:,None,0]-pos[:,:,0];dy=u[:,None,1]-pos[:,:,1];rx=cs*dx+sn*dy;ry=-sn*dx+cs*dy
        d=np.stack([rx,ry],axis=2)/np.exp(ls);z=np.exp(-.5*(d*d).sum(2));amp=(P[:,:,:nf]*F[:,None,:]).sum(2)
        mu=A@beta+(amp*z).sum(1);raw=h@gamma+((P[:,:,nf]*z).sum(1) if hetero else 0.)
        return mu,raw,gamma,j,P,d,z,amp,ls,cs,sn,rx,ry
    def fun(w):
        mu,raw,gamma,j,P,d,z,amp,ls,cs,sn,rx,ry=calc(w,A,u,g,F,h)
        sd=np.exp(np.clip(raw,-2.5,2.5));e=(Y-mu)/sd;t=(th-mu)/sd
        lc=log_ndtr(t);mills=np.exp(np.clip(-.5*t*t-.5*np.log(2*np.pi)-lc,-40,35))
        L=np.where(c,-lc,np.log(sd)+.5*e**2+.5*np.log(2*np.pi));m=wt*np.where(c,mills/sd,-e/sd);s=wt*np.where(c,t*mills,1-e*e)*((raw>-2.5)&(raw<2.5))
        grad=np.zeros_like(P);grad[:,:,:nf]=z[:,:,None]*F[:,None,:]*m[:,None,None]
        if hetero:grad[:,:,nf]=z*s[:,None]
        sx=np.exp(ls[:,:,0]);sy=np.exp(ls[:,:,1]);mult=(amp*m[:,None]+(P[:,:,nf]*s[:,None] if hetero else 0.))*z
        grad[:,:,off]=mult*(d[:,:,0]*cs/sx-d[:,:,1]*sn/sy)
        grad[:,:,off+1]=mult*(d[:,:,0]*sn/sx+d[:,:,1]*cs/sy)
        grad[:,:,off+2:off+4]=mult[:,:,None]*d*d*((P[:,:,off+2:off+4]>-1.7)&(P[:,:,off+2:off+4]<1.3))
        grad[:,:,-1]=mult*(-d[:,:,0]*ry/sx+d[:,:,1]*rx/sy)
        dj=np.zeros_like(j);np.add.at(dj,g,grad)
        j0=np.zeros_like(j);j0[:,:,off+2:off+4]=np.log(.75);delta=j-j0
        pj=np.array([.30,.9,.9,.9,1.2,1.2,1.2,1.3,2.,.08,.08,.12,.12,.10])
        return wt@L+.025*(pen@w[:n]**2)+.08*(pg@gamma**2)+penalty*np.sum(pj*delta**2)/nc,np.r_[A.T@m+.05*pen*w[:n],h.T@s+.16*pg*gamma,(dj+2*penalty*pj*delta/nc).ravel()]
    rng=np.random.default_rng(100);fs=[]
    for rep in range(2):
        w=np.zeros(n+k+nc*K*Pdim);w[0]=np.median(Y);w[n]=np.log(max(.25,np.std(Y)));j=w[n+k:].reshape(nc,K,Pdim);j[:,:,off+2:off+4]=np.log(.75)
        j[:,:,0]=rng.normal(0,.35,(nc,K));j[:,:,off:off+2]=rng.normal(0,.7,(nc,K,2))
        if rep==0:
            for t in range(K):
                j[:,t,off:off+2]=[[0.,0.],[.8,-.5],[-.7,.8],[.8,.8]][t];j[:,t,0]=[.3,-.25,.2,-.22][t]
        o=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-9});fs.append(o)
    o=min(fs,key=lambda o:o.fun);mu,raw,*_=calc(o.x,V,b,iq,Fq,hq);sd=np.exp(np.clip(raw,-2.5,2.5))
    F=ndtr((transform(GRID[1:]+.05,kind)[None,:]-mu[:,None])/sd[:,None])
    return F,{'converged':bool(o.success),'nit':int(o.nit),'objective':float(o.fun)}

def experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,names=None):
    y=tr.discount.to_numpy();coords=geom(tr,q)
    _,_,A,B,AA,BB,*_=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich');X,V=positive_design(A,B)
    p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
    E,Eq=compact(H,M),compact(Hq,Mq);out={};diag={}
    for name in (names or CONFIGS):
        F,diag[name]=fit_field2(X,V,y,tr,q,coords,E,Eq,CONFIGS[name])
        out[name]=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F]))
    return out,diag
def run(job):
    import json,time
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    ref=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    out,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq)
    a=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P99=ref.P99.to_numpy(),**out))
    a.to_csv(ROOT/f'p100_work/modulated_{s}_{f}.csv',index=False)
    (ROOT/f'p100_work/modulated_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),sorted((abs(a.y-(.7*a.P99+.3*v)).mean(),k) for k,v in out.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
