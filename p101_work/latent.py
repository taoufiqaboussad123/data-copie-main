"""P101: conditional latent condition classes. Joint likelihood of observed
auxiliary anomalies/presence and censored/zero-inflated discount. Cross-fitted
anomaly features are target-free (P100). Queries never provide discount.

P(Z|static/context), p(auxiliary observations|Z), p(discount|Z,X).
Learn the posterior of Z from observable auxiliaries, not hard-imputed class.
"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p99_work'));sys.path.insert(0,str(ROOT/'p100_work'))
from structural import *
from tobit import matrix,transform
from calibrate_hedonic import get_hed,compact
from scipy.special import logsumexp,log_ndtr,ndtr
from sklearn.decomposition import PCA
CONFIGS={
 'latent2':(2,.6,.06,.05,'raw',1.),
 'latent3':(3,.6,.06,.05,'raw',1.),
 'latent4':(4,.6,.06,.05,'raw',1.),
 'latent3_supervised':(3,.25,.04,.04,'raw',1.),
 'latent3_hard':(3,.5,.06,.05,'raw',2.5),
 'latent3_asinh':(3,.5,.06,.05,'asinh',1.),
}
def blocks(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq):
    _,_,A,B,AA,BB,*_=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich')
    X,V=positive_design(A,B)
    E,Eq=compact(H,M),compact(Hq,Mq)
    # smaller structural design for tail incl target-free anomaly profile;
    # retain many informative features from the historical fold.
    def stand(a,b):
        im=SimpleImputer(strategy='median',keep_empty_features=True);a=im.fit_transform(a);b=im.transform(b);ss=StandardScaler().fit(a)
        return np.clip(ss.transform(a),-4,4),np.clip(ss.transform(b),-4,4)
    f,fq=stand(np.c_[F,E],np.c_[Fq,Eq]);X=np.c_[X,.65*f];V=np.c_[V,.65*fq]
    # City-scale spatial features (smooth localized basis) for severity and gate.
    sa,sb,ga,gb,xy,xq=geo_basis(tr,q)
    X=np.c_[X,.50*sa];V=np.c_[V,.50*sb]
    # Latent class prior uses static context, not auxiliary residuals.
    ra,rb,ca,cb=raw_design(tr,q);idx=[0,8,18,19,20,21,22,23,24,26]
    a,b=stand(np.c_[ra[:,idx],ga],np.c_[rb[:,idx],gb]);A0=np.c_[np.ones(len(a)),a,ca*.65,sa*.30];B0=np.c_[np.ones(len(b)),b,cb*.65,sb*.30]
    # conditional effects of latent class (shared regularized slope deviations)
    def prof(t):
        age=(2019-t.reg_year.to_numpy(float)-10)/8
        km=np.nan_to_num((np.log1p(t.km.to_numpy(float))-10.5)/2,nan=0)
        lp=(normalize(t)-11)/1.0
        d=t.seller_type.eq('dealer').to_numpy(float);firm=t.price_firm.to_numpy(float);m=t.km.isna().to_numpy(float)
        return np.c_[np.ones(len(t)),d,firm,m,np.clip(age,-2,2),np.clip(km,-2,2),np.clip(lp,-2,2)]
    L,Lq=prof(tr),prof(q)
    # Residualized observed auxiliaries: log asking price, observed km, photos,
    # description, title length, seller activity, tenure.
    # Add price anomaly conditional on recorded km from P99 ask-only kernel.
    U=np.c_[F[:,:7],np.median(H[:,:36:4],axis=1)]
    Uq=np.c_[Fq[:,:7],np.median(Hq[:,:36:4],axis=1)]
    # raw missing odometers yield missing continuous emission, not an imputed zero
    U[tr.km.isna().to_numpy(),1]=np.nan;Uq[q.km.isna().to_numpy(),1]=np.nan
    loc=np.nanmean(U,axis=0);sc=np.maximum(np.nanstd(U,axis=0),.10)
    U=np.clip((U-loc)/sc,-5,5);Uq=np.clip((Uq-loc)/sc,-5,5)
    def flags(t):return np.column_stack([t.km.isna(),t.version.isna(),t.color.isna(),t.service_history.isna(),t.service_history.eq('oui'),t.first_owner,t.phone_verified,t.price_firm])
    return X,V,A0,B0,L,Lq,U,Uq,flags(tr).astype(float),flags(q).astype(float)

def fit(tr,q,blocks_,config):
    K,auxpower,reg,reggate,kind,hard=config
    X,V,A,B,L,Lq,U,Uq,W,Wq=blocks_;y=tr.discount.to_numpy(float)
    n,p=X.shape;zdim=A.shape[1];ld=L.shape[1];m=U.shape[1];bq=W.shape[1]
    # auxiliary observed dimensions modeled by component-specific robust Gaussian
    # means/scales. Missing km is explicitly a binary emission as well.
    R=np.isfinite(U);Rq=np.isfinite(Uq);U=np.nan_to_num(U);Uq=np.nan_to_num(Uq)
    yp=transform(y,kind);th=transform(.35,kind)
    zero=y==0;low=(y>0)&(y<=.3);pos=y>.3
    wt=np.where((2019-tr.reg_year>=12)|tr.km.isna(),hard,1.).astype(float);wt/=wt.sum()
    # Location and gate depend on X; class-specific offsets/interactions L.
    # Separate modest scale profile prevents the mixture explaining all tails
    # through unregularized variance collapse.
    H=np.c_[L,X[:,[1,2,3,9,10,11,12,13]]];Hq=np.c_[Lq,V[:,[1,2,3,9,10,11,12,13]]]
    hd=H.shape[1]
    shapes=[(zdim,K),(p,),(ld,K),(p,),(ld,K),(hd,),(K,),(K,m),(K,m),(K,bq)]
    sizes=np.cumsum([0]+[int(np.prod(t)) for t in shapes])
    penx=np.ones(p);penx[0]=.01;penh=np.ones(hd);penh[0]=.015;pz=np.ones(zdim);pz[0]=.08
    def unpack(w):return [w[sizes[i]:sizes[i+1]].reshape(t) for i,t in enumerate(shapes)]
    def state(w,X,A,L,U,R,W,H):
        Z,b0,d0,b,d,g,gs,um,us,wb=unpack(w)
        logits=A@Z;prior=logits-logsumexp(logits,axis=1)[:,None]
        # robust auxiliary Student t df=5, mask unobserved km.
        rawus=np.clip(us,-1.3,1.3);sd=np.exp(rawus);err=(U[:,None,:]-um[None,:,:])/sd[None,:,:]
        llc=np.sum(R[:,None,:]*(-rawus[None,:,:]-3*np.log1p(err**2/5)),axis=2)
        llb=W@wb.T-np.logaddexp(0,wb).sum(1)[None,:]
        zlog=X@b0;eta=zlog[:,None]+L@d0
        mu=(X@b)[:,None]+L@d
        raw=(H@g)[:,None]+gs[None,:];sig=np.exp(np.clip(raw,-2.5,2.5))
        return prior,llc,llb,eta,mu,raw,sig,err
    def fun(w):
        Z,b0,d0,b,d,g,gs,um,us,wb=unpack(w)
        prior,llc,llb,eta,mu,raw,sd,err=state(w,X,A,L,U,R,W,H)
        # Zero atom, and censored positive latent distribution including atom .3
        gate=np.logaddexp(0,eta);a=(th-mu)/sd;e=(yp[:,None]-mu)/sd
        lc=log_ndtr(a);mills=np.exp(np.clip(-.5*a*a-.5*np.log(2*np.pi)-lc,-40,32))
        ll=np.where(zero[:,None],eta-gate,-gate+np.where(low[:,None],lc,-np.log(sd)-.5*e*e-.5*np.log(2*np.pi)))
        joint=prior+auxpower*(llc+llb)+ll
        norm=logsumexp(joint,axis=1);resp=np.exp(joint-norm[:,None]);rr=wt[:,None]*resp
        loss=-wt@norm
        # derivative of negative log marginal of mixture
        zerr=wt[:,None]*np.exp(prior)-rr
        q0=rr*(expit(eta)-zero[:,None])
        dm=rr*np.where(zero[:,None],0,np.where(low[:,None],mills/sd,-e/sd))
        ds=rr*np.where(zero[:,None],0,np.where(low[:,None],a*mills,1-e*e))*((raw>-2.5)&(raw<2.5))
        au=rr[:,:,None]*R[:,None,:]*auxpower
        umgrad=np.sum(au*(-6*err/(5+err**2)/np.exp(np.clip(us,-1.3,1.3))[None,:,:]),axis=0)
        usgrad=np.sum(au*(1-6*err**2/(5+err**2)),axis=0)*((us>-1.3)&(us<1.3))
        wbgrad=auxpower*(rr.sum(0)[:,None]*expit(wb)-rr.T@W)
        # stagewise shrinkage to control class effects with ~4000 rows.
        loss+=reggate*np.sum(pz[:,None]*Z**2)/K+reg*(penx@b0**2+penx@b**2)+.025*np.sum(d0**2+d**2)/K+.10*(penh@g**2)+.025*np.mean(gs**2)+.01*np.mean(um**2)+.025*np.mean(us**2)+.005*np.mean(wb**2)
        grad=[A.T@zerr+2*reggate*pz[:,None]*Z/K,X.T@q0.sum(1)+2*reg*penx*b0,L.T@q0+.05*d0/K,
              X.T@dm.sum(1)+2*reg*penx*b,L.T@dm+.05*d/K,H.T@ds.sum(1)+.20*penh*g,ds.sum(0)+.05*gs/K,
              umgrad+.02*um/(K*m),usgrad+.05*us/(K*m),wbgrad+.01*wb/(K*bq)]
        return loss,np.concatenate([a.ravel() for a in grad])
    rng=np.random.default_rng(101);fits=[]
    for rep in range(2):
        w=np.zeros(sizes[-1]);Z,b0,d0,b,d,g,gs,um,us,wb=unpack(w)
        b0[0]=logit(np.clip(np.mean(zero),.02,.98));b[0]=np.median(yp[~zero]);g[0]=np.log(max(.3,np.std(yp[~zero])))
        d[0]=np.linspace(-.45,.45,K);d0[0]=np.linspace(.4,-.4,K)
        um[:]=rng.normal(0,.35,(K,m));wb[:]=logit(np.clip(W.mean(0),.03,.97))+rng.normal(0,.25,(K,bq))
        if rep:Z[:]=rng.normal(0,.035,Z.shape);d[0]=rng.normal(0,.4,K)
        opt=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':220,'ftol':1e-9,'gtol':1e-5});fits.append(opt)
    opt=min(fits,key=lambda o:o.fun)
    prior,llc,llb,eta,mu,raw,sd,_=state(opt.x,V,B,Lq,Uq,Rq,Wq,Hq)
    z=prior+auxpower*(llc+llb);prob=np.exp(z-logsumexp(z,axis=1)[:,None])
    p0=expit(eta)
    F=np.sum(prob[:,:,None]*(p0[:,:,None]+(1-p0[:,:,None])*ndtr((transform(GRID[1:]+.05,kind)[None,None,:]-mu[:,:,None])/sd[:,:,None])),axis=1)
    pred=median(np.column_stack([np.sum(prob*p0,axis=1),F]))
    return pred,{'converged':bool(opt.success),'nit':int(opt.nit),'objective':float(opt.fun),'class_mass':prob.mean(0).tolist(),'entropy':float(np.mean(-np.sum(prob*np.log(np.maximum(prob,1e-15)),axis=1)))}
def experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq,names=None):
    Z=blocks(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq);out={};diag={}
    for name in (names or CONFIGS):
        out[name],diag[name]=fit(tr,q,Z,CONFIGS[name])
    return out,diag
def run(job):
    import json,time
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    a=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(a['it'],it) and np.array_equal(a['iv'],iv);F,Fq=a['F'],a['Fq']
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    out,diag=experts(tr,q,C,D,M,Mq,N,Nq,G,Gq,H,Hq,F,Fq)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out))
    res.to_csv(ROOT/f'p101_work/latent_{s}_{f}.csv',index=False);(ROOT/f'p101_work/latent_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*v)).mean(),k) for k,v in out.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
