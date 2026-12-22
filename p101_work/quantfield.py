"""P101: optimize the MAE-relevant conditional quantile directly, rather than
Gaussian censored likelihood. Each positive sample has a quantile level
tau=(.5-p0)/(1-p0) determined by an inner crossfit zero classifier. Learn
multilevel pinball loss with nonlinear spatial location/scale functions.
"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from tobit import matrix,transform
from hotspot import geom
from calibrate_hedonic import get_hed,compact
from scipy.special import logsumexp
CONFIGS={
 'quant_raw':(4,.018,'raw',1.,'gauss'),
 'quant_zone':(4,.018,'raw',1.,'mixed'),
 'quant_hard':(4,.018,'raw',2.5,'mixed'),
 'quant_asinh':(4,.018,'asinh',1.,'mixed'),
}
def block(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq):
    _,_,A,B,AA,BB,*_=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich');X,V=positive_design(A,B);E,Eq=compact(H,M),compact(Hq,Mq)
    im=SimpleImputer(strategy='median',keep_empty_features=True);a=im.fit_transform(np.c_[E,F]);b=im.transform(np.c_[Eq,Fq]);sc=StandardScaler().fit(a)
    X=np.c_[X,np.clip(sc.transform(a),-4,4)*.65];V=np.c_[V,np.clip(sc.transform(b),-4,4)*.65]
    # modest zero-gate input based on rich features + spatial basis; crossfit
    # the reference zero probabilities without using heldout reference labels
    Z=np.c_[A,np.clip(sc.transform(a),-4,4)*.65];W=np.c_[B,np.clip(sc.transform(b),-4,4)*.65]
    y=tr.discount.to_numpy();p0=np.zeros(len(tr))
    for a,b in GroupKFold(4).split(tr,groups=tr.seller_id):
        l=LogisticRegression(C=.12,max_iter=320,solver='lbfgs').fit(Z[a],y[a]==0);p0[b]=l.predict_proba(Z[b])[:,1]
    l=LogisticRegression(C=.12,max_iter=320,solver='lbfgs').fit(Z,y==0);p0q=l.predict_proba(W)[:,1]
    p0=.8*p0+.2*np.clip(C[:,14],.005,.995);p0q=.8*p0q+.2*np.clip(D[:,14],.005,.995)
    def profile(t):
        age=(2019-t.reg_year.to_numpy(float)-10)/8;km=np.nan_to_num((np.log1p(t.km.to_numpy(float))-10.5)/2,nan=0);lp=(normalize(t)-11)
        dealer=t.seller_type.eq('dealer').to_numpy(float);firm=t.price_firm.to_numpy(float);missing=t.km.isna().to_numpy(float)
        return np.c_[np.ones(len(t)),dealer,firm,missing,np.clip(age,-2,2)*.7,np.clip(km,-2,2)*.65,np.clip(lp,-2,2)*.7,(1-dealer)*(1-firm)*np.clip(age,-2,2)*.6]
    return X,V,profile(tr),profile(q),p0,p0q
def inverse(z,kind):
    return 5*z if kind=='raw' else 4*np.sinh(z)
def fit(tr,q,block_,config,budget=900):
    K,reg,kind,hard,style=config
    X,V,F,Fq,p0,p0q=block_;a,b,ix,iq,nc=geom(tr,q);y=tr.discount.to_numpy();i=y>0;Y=transform(y[i],kind);th=transform(.3,kind)
    A=X[i];u=a[i];g=ix[i];F=F[i];n=A.shape[1];nf=F.shape[1];jj=[0,1,2,3,5,7,8,9,10,11,12,13];h=A[:,jj];hq=V[:,jj];k=h.shape[1]
    tau=np.clip((.5-p0[i])/np.maximum(1-p0[i],1e-6),.03,.5)
    tauq=np.clip((.5-p0q)/np.maximum(1-p0q,1e-6),.03,.5)
    # Fit varying target quantile and two additional quantiles for shape and
    # regularization. Only the first is the final decision. 
    levels=np.column_stack([tau,np.full(len(tau),.22),np.full(len(tau),.50)])
    zz=ndtri(levels)
    wt=np.where(((2019-tr.reg_year>=12)|tr.km.isna()).to_numpy()[i],hard,1.).astype(float)
    # examples having p0>0.5 not informative for final positive quantile;
    # still contribute to stabilizing the latent conditional quantile shape.
    wt/=wt.sum();W=wt[:,None]*np.column_stack([np.where(p0[i]>.5,.20,1.),np.full(len(tau),.27),np.full(len(tau),.32)]);W/=W.sum()
    pen=np.ones(n);pen[0]=.005;pg=np.ones(k);pg[0]=.02;off=nf+1;Pdim=off+5
    mixed=(np.arange(K)%2==1)&(style=='mixed')
    def calc(w,A,u,g,F,h,zz):
        beta=w[:n];gamma=w[n:n+k];j=w[n+k:].reshape(nc,K,Pdim);P=j[g]
        pos=P[:,:,off:off+2];ls=np.clip(P[:,:,off+2:off+4],-1.7,1.3);angle=P[:,:,-1];cs=np.cos(angle);sn=np.sin(angle)
        dx=u[:,None,0]-pos[:,:,0];dy=u[:,None,1]-pos[:,:,1];rx=cs*dx+sn*dy;ry=-sn*dx+cs*dy
        d=np.stack([rx,ry],axis=2)/np.exp(ls);r2=(d*d).sum(2)
        z=np.where(mixed[None,:],expit(2.5*(1-r2)),np.exp(-.5*r2));dz=np.where(mixed[None,:],5*z*(1-z),z)
        amp=(P[:,:,:nf]*F[:,None,:]).sum(2);mu=A@beta+(amp*z).sum(1);raw=h@gamma+(P[:,:,nf]*z).sum(1);sd=np.exp(np.clip(raw,-2.5,2.5))
        latent=mu[:,None]+sd[:,None]*zz
        # smooth floor at .3 in transformed space; final projection exactly .3
        q=th+np.logaddexp(0,25*(latent-th))/25
        return q,latent,raw,sd,j,P,d,z,dz,amp,ls,cs,sn,rx,ry
    def fun(w):
        q,latent,raw,sd,j,P,d,z,dz,amp,ls,cs,sn,rx,ry=calc(w,A,u,g,F,h,zz)
        r=Y[:,None]-q;smooth=np.sqrt(r*r+.035**2);L=.5*smooth+(levels-.5)*r
        dq=-W*(.5*r/smooth+levels-.5)*expit(25*(latent-th))
        m=dq.sum(1);s=(dq*sd[:,None]*zz).sum(1)*((raw>-2.5)&(raw<2.5))
        grad=np.zeros_like(P);grad[:,:,:nf]=z[:,:,None]*F[:,None,:]*m[:,None,None];grad[:,:,nf]=z*s[:,None]
        sx=np.exp(ls[:,:,0]);sy=np.exp(ls[:,:,1]);mult=(amp*m[:,None]+P[:,:,nf]*s[:,None])*dz
        grad[:,:,off]=mult*(d[:,:,0]*cs/sx-d[:,:,1]*sn/sy);grad[:,:,off+1]=mult*(d[:,:,0]*sn/sx+d[:,:,1]*cs/sy)
        grad[:,:,off+2:off+4]=mult[:,:,None]*d*d*((P[:,:,off+2:off+4]>-1.7)&(P[:,:,off+2:off+4]<1.3))
        grad[:,:,-1]=mult*(-d[:,:,0]*ry/sx+d[:,:,1]*rx/sy)
        dj=np.zeros_like(j);np.add.at(dj,g,grad)
        j0=np.zeros_like(j);j0[:,:,off+2:off+4]=np.log(.85);delta=j-j0
        pj=np.array([.3,.9,.9,.9,1.2,1.2,1.2,1.3,2.,.08,.08,.12,.12,.1])
        # Smaller penalty appropriate for pinball (vs likelihood)
        rr=.45*reg
        return np.sum(W*L)+.012*(pen@w[:n]**2)+.04*(pg@w[n:n+k]**2)+rr*np.sum(pj*delta**2)/nc,np.r_[A.T@m+.024*pen*w[:n],h.T@s+.08*pg*w[n:n+k],(dj+2*rr*pj*delta/nc).ravel()]
    rng=np.random.default_rng(101);fits=[]
    for rep in range(2):
        w=np.zeros(n+k+nc*K*Pdim);w[0]=np.median(Y);w[n]=np.log(max(.2,np.std(Y)))
        j=w[n+k:].reshape(nc,K,Pdim);j[:,:,off+2:off+4]=np.log(.85);j[:,:,0]=rng.normal(0,.3,(nc,K));j[:,:,off:off+2]=rng.normal(0,.7,(nc,K,2))
        if rep==0:
            for t in range(K):j[:,t,off:off+2]=[[0.,0.],[.8,-.5],[-.7,.8],[.8,.8]][t];j[:,t,0]=[.3,-.25,.2,-.22][t]
        o=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':budget,'ftol':1e-10,'gtol':1e-5});fits.append(o)
    o=min(fits,key=lambda o:o.fun)
    _,latent,*_=calc(o.x,V,b,iq,Fq,hq,ndtri(tauq)[:,None]);out=np.where(p0q>=.5,0.,np.maximum(.3,inverse(latent[:,0],kind)))
    return out,{'converged':bool(o.success),'nit':int(o.nit),'objective':float(o.fun)}
def experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,names=None,budget=900):
    Z=block(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq);out={};diag={}
    for name in (names or CONFIGS):out[name],diag[name]=fit(tr,q,Z,CONFIGS[name],budget)
    return out,diag
def run(job):
    import time,json
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    a=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(a['it'],it) and np.array_equal(a['iv'],iv);F,Fq=a['F'],a['Fq']
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    out,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p101_work/quantfield_{s}_{f}.csv',index=False)
    (ROOT/f'p101_work/quantfield_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*v)).mean(),k) for k,v in out.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
