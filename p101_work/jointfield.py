"""P101 joint zero-gate/positive severity/auxiliary spatial field. Shared
learned elliptical shapes for Bernoulli zero, censored continuous severity,
heteroskedasticity, and (optionally) target-free economic/presentation anomalies.
Mix Gaussian bumps with soft geographical zones (plateau-shaped sigmoids).
"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from tobit import matrix,transform
from hotspot import geom
from calibrate_hedonic import get_hed,compact
from scipy.special import log_ndtr,ndtr
CONFIGS={
 'joint_gauss':(4,.018,0.,'gauss','raw',1.),
 'joint_zone':(4,.018,0.,'mixed','raw',1.),
 'joint_aux':(4,.018,.25,'mixed','raw',1.),
 'joint_aux_hard':(4,.018,.25,'mixed','raw',2.),
 'joint_aux_asinh':(4,.018,.25,'mixed','asinh',1.)
}
def design(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq):
    _,_,A,B,AA,BB,*_=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich')
    X,V=positive_design(A,B);E,Eq=compact(H,M),compact(Hq,Mq)
    im=SimpleImputer(strategy='median',keep_empty_features=True);z=im.fit_transform(np.c_[E,F]);zq=im.transform(np.c_[Eq,Fq]);sc=StandardScaler().fit(z)
    # mostly P100 baseline plus anomalies; do not add huge independent spatial bases
    X=np.c_[X,np.clip(sc.transform(z),-4,4)*.60];V=np.c_[V,np.clip(sc.transform(zq),-4,4)*.60]
    def profile(t):
        age=(2019-t.reg_year.to_numpy(float)-10)/8;km=np.nan_to_num((np.log1p(t.km.to_numpy(float))-10.5)/2,nan=0);lp=(normalize(t)-11)
        dealer=t.seller_type.eq('dealer').to_numpy(float);firm=t.price_firm.to_numpy(float);missing=t.km.isna().to_numpy(float)
        return np.c_[np.ones(len(t)),dealer,firm,missing,np.clip(age,-2,2)*.7,np.clip(km,-2,2)*.65,np.clip(lp,-2,2)*.7,(1-dealer)*(1-firm)*np.clip(age,-2,2)*.6]
    p,pq=profile(tr),profile(q)
    # spatial auxiliary response = price residual, km residual, ad quality;
    # These are only target-free covariates. Avoid imputing missing km anomaly.
    u=np.c_[np.median(H[:,:36:4],axis=1), F[:,1], F[:,2],F[:,3]]
    u[tr.km.isna().to_numpy(),1]=np.nan;u=(u-np.nanmean(u,axis=0))/np.maximum(np.nanstd(u,axis=0),.15)
    u=np.clip(u,-4,4)
    return X,V,p,pq,u,A,B,AA,BB

def fit(tr,q,des,config,budget=1000):
    K,reg,auxw,style,kind,hard=config[:6];focus=config[6] if len(config)>6 else 'hard'
    X,V,F,Fq,aux,A,B,AA,BB=des
    a,b,ix,iq,nc=geom(tr,q);y=tr.discount.to_numpy();Y=transform(y,kind);zero=y==0;atom=(y>0)&(y<=.3);th=transform(.35,kind)
    n,p=X.shape;nf=F.shape[1];na=aux.shape[1]
    jj=[0,1,2,3,5,7,8,9,10,11,12,13];h=X[:,jj];hq=V[:,jj];nh=h.shape[1]
    pen=np.ones(p);pen[0]=.005;pg=np.ones(nh);pg[0]=.02
    # p coefficients for each of gate/mu; nh scale; aux baseline groups
    # field params: nf gate, nf location, one scale, na auxiliary, then 5 geometry.
    ng=2*nf+1+na;Pdim=ng+5
    flag=((2019-tr.reg_year>=12)|tr.km.isna()) if focus=='hard' else ((tr.seller_type.eq('dealer')&tr.price_firm.eq(0)) if focus=='dealer' else ((2019-tr.reg_year>=12)&tr.km.notna()))
    wt=np.where(flag,hard,1.).astype(float);wt/=wt.sum()
    mask=np.isfinite(aux);aux=np.nan_to_num(aux)
    mix=(np.arange(K)%2==1)&(style=='mixed') # alternating bump/soft region
    def calc(w,A,u,g,F,h):
        beta=w[:p];gamma=w[p:2*p];gs=w[2*p:2*p+nh];ea=w[2*p+nh:2*p+nh+nf*na].reshape(nf,na)
        j=w[2*p+nh+nf*na:].reshape(nc,K,Pdim);P=j[g]
        pos=P[:,:,ng:ng+2];ls=np.clip(P[:,:,ng+2:ng+4],-1.7,1.3);angle=P[:,:,-1];cs=np.cos(angle);sn=np.sin(angle)
        dx=u[:,None,0]-pos[:,:,0];dy=u[:,None,1]-pos[:,:,1];rx=cs*dx+sn*dy;ry=-sn*dx+cs*dy
        d=np.stack([rx,ry],axis=2)/np.exp(ls);r2=(d*d).sum(2)
        z=np.where(mix[None,:],expit(2.5*(1-r2)),np.exp(-.5*r2))
        # derivative multiplier for r2 when expressing gradients as -0.5 dr2
        dz=np.where(mix[None,:],5*z*(1-z),z)
        a0=(P[:,:,:nf]*F[:,None,:]).sum(2);am=(P[:,:,nf:2*nf]*F[:,None,:]).sum(2);as_=P[:,:,2*nf]
        eta=A@beta+(a0*z).sum(1);mu=A@gamma+(am*z).sum(1);raw=h@gs+(as_*z).sum(1)
        au=F@ea+np.einsum('ijk,ij->ik',P[:,:,2*nf+1:ng],z)
        return eta,mu,raw,au,j,P,d,z,dz,a0,am,as_,ls,cs,sn,rx,ry
    def fun(w):
        eta,mu,raw,au,j,P,d,z,dz,a0,am,as_,ls,cs,sn,rx,ry=calc(w,X,a,ix,F,h)
        sd=np.exp(np.clip(raw,-2.5,2.5));e=(Y-mu)/sd;t=(th-mu)/sd;lc=log_ndtr(t)
        mills=np.exp(np.clip(-.5*t*t-.5*np.log(2*np.pi)-lc,-40,35))
        L=np.logaddexp(0,eta)-zero*eta+np.where(zero,0,np.where(atom,-lc,np.log(sd)+.5*e**2+.5*np.log(2*np.pi)))
        g0=wt*(expit(eta)-zero)
        m=wt*np.where(zero,0,np.where(atom,mills/sd,-e/sd));s=wt*np.where(zero,0,np.where(atom,t*mills,1-e*e))*((raw>-2.5)&(raw<2.5))
        # auxiliary Student-t loss with fixed unit scale (standardized)
        ae=au-aux;ll=3*np.log1p(ae**2/5)*mask;ga=auxw*wt[:,None]*mask*6*ae/(5+ae**2)/na
        grad=np.zeros_like(P)
        grad[:,:,:nf]=z[:,:,None]*F[:,None,:]*g0[:,None,None]
        grad[:,:,nf:2*nf]=z[:,:,None]*F[:,None,:]*m[:,None,None]
        grad[:,:,2*nf]=z*s[:,None]
        grad[:,:,2*nf+1:ng]=z[:,:,None]*ga[:,None,:]
        mult=(a0*g0[:,None]+am*m[:,None]+as_*s[:,None]+(P[:,:,2*nf+1:ng]*ga[:,None,:]).sum(2))*dz
        sx=np.exp(ls[:,:,0]);sy=np.exp(ls[:,:,1])
        grad[:,:,ng]=mult*(d[:,:,0]*cs/sx-d[:,:,1]*sn/sy)
        grad[:,:,ng+1]=mult*(d[:,:,0]*sn/sx+d[:,:,1]*cs/sy)
        grad[:,:,ng+2:ng+4]=mult[:,:,None]*d*d*((P[:,:,ng+2:ng+4]>-1.7)&(P[:,:,ng+2:ng+4]<1.3))
        grad[:,:,-1]=mult*(-d[:,:,0]*ry/sx+d[:,:,1]*rx/sy)
        dj=np.zeros_like(j);np.add.at(dj,ix,grad)
        j0=np.zeros_like(j);j0[:,:,ng+2:ng+4]=np.log(.85);delta=j-j0
        pj=np.r_[[.35,.9,.9,.9,1.2,1.2,1.2,1.3],[.30,.9,.9,.9,1.2,1.2,1.2,1.3],2.,np.ones(na)*1.5,.08,.08,.12,.12,.10]
        ea=w[2*p+nh:2*p+nh+nf*na].reshape(nf,na)
        loss=wt@L+auxw*(wt@ll.mean(1))+.022*(pen@w[:p]**2)+.025*(pen@w[p:2*p]**2)+.08*(pg@w[2*p:2*p+nh]**2)+.025*np.sum(ea*ea)+reg*np.sum(pj*delta**2)/nc
        gg=np.r_[X.T@g0+.044*pen*w[:p],X.T@m+.05*pen*w[p:2*p],h.T@s+.16*pg*w[2*p:2*p+nh],(F.T@ga+.05*ea).ravel(),(dj+2*reg*pj*delta/nc).ravel()]
        return loss,gg
    rng=np.random.default_rng(101);fits=[]
    for rep in range(2):
        w=np.zeros(2*p+nh+nf*na+nc*K*Pdim);w[0]=logit(np.clip(zero.mean(),.02,.98));w[p]=np.median(Y[~zero]);w[2*p]=np.log(max(.25,np.std(Y[~zero])))
        j=w[2*p+nh+nf*na:].reshape(nc,K,Pdim);j[:,:,ng+2:ng+4]=np.log(.85)
        j[:,:,0]=rng.normal(0,.25,(nc,K));j[:,:,nf]=rng.normal(0,.35,(nc,K));j[:,:,ng:ng+2]=rng.normal(0,.7,(nc,K,2))
        if rep==0:
            for t in range(K):j[:,t,ng:ng+2]=[[0.,0.],[.8,-.5],[-.7,.8],[.8,.8]][t];j[:,t,nf]=[.3,-.25,.2,-.22][t]
        fit=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':budget,'ftol':1e-9,'gtol':1e-5});fits.append(fit)
    fit=min(fits,key=lambda o:o.fun);eta,mu,raw,*_=calc(fit.x,V,b,iq,Fq,hq)
    sd=np.exp(np.clip(raw,-2.5,2.5));p0=expit(eta)
    F=ndtr((transform(GRID[1:]+.05,kind)[None,:]-mu[:,None])/sd[:,None])
    diag={'converged':bool(fit.success),'nit':int(fit.nit),'objective':float(fit.fun)}
    return p0,F,diag
def experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,names=None,budget=1000):
    Z=design(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq);X,V,pr,pq,u,A,B,AA,BB=Z
    y=tr.discount.to_numpy();p0,_=gate(A,B,AA,BB,y,'log_0.12');z,_=gate(A,B,AA,BB,y,'hgb');p0=.65*p0+.35*z
    out={};diag={}
    for name in (names or CONFIGS):
        p,c,diag[name]=fit(tr,q,Z,CONFIGS[name],budget)
        out[name]=median(np.column_stack([p,p[:,None]+(1-p[:,None])*c]))
        z=.5*p+.5*p0
        out[name+'_gatepool']=median(np.column_stack([z,z[:,None]+(1-z[:,None])*c]))
    return out,diag
def run(job):
    import time,json
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    a=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(a['it'],it) and np.array_equal(a['iv'],iv);F,Fq=a['F'],a['Fq']
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    out,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p101_work/jointfield_{s}_{f}.csv',index=False)
    (ROOT/f'p101_work/jointfield_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*v)).mean(),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
