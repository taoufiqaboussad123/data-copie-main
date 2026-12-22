"""P101: latent annual-mileage mixture with a pattern-mixture missingness tilt.
The true missing km is not identified. Known mileage is represented by 6 classes.
p(K | X, observed) fitted to known odometers; missing class probabilities are
tilted, regularized and integrated in P(discount | X,M). No imputed point km.
Artificial masking validates recovery of KNOWN mileage classes, not true MNAR.
"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from tobit import transform
from hotspot import geom
from scipy.special import logsumexp,log_ndtr,ndtr
from sklearn.metrics import log_loss
K=6
BINS=np.array([0,3000,7000,12000,20000])
CONFIGS={
 'mar_raw':('raw',0.,.06,.06,1.),
 'mnar_raw':('raw',1.,.06,.06,1.),
 'mnar_raw_flex':('raw',1.,.012,.035,1.),
 'mnar_asinh':('asinh',1.,.06,.06,1.),
 'mnar_hard':('raw',1.,.06,.05,2.5),
}
def classes(t):
    a=t.km.to_numpy(float)/np.maximum(1,2019-t.reg_year.to_numpy(float));return np.searchsorted(BINS,a,side='left'),np.isfinite(a),a
def designs(tr,q):
    a,b,ca,cb=raw_design(tr,q);u,v,ix,iq,nc=geom(tr,q)
    # remove exactly age-adjusted km, raw km, log km, km missingness;
    # no other raw predictor is built from km.
    col=[i for i in range(a.shape[1]) if i not in [1,2,3,6]]
    a=a[:,col];b=b[:,col]
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);a=im.fit_transform(a);b=im.transform(b)
    sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    cen=np.array([(x,y) for x in [-1.3,0,1.3] for y in [-1.3,0,1.3]])
    def geo(z,g):
        f=np.column_stack([z,z**2,z[:,0]*z[:,1],np.exp(-cdist(z,cen,'sqeuclidean')/(2*.65**2)),np.exp(-cdist(z,cen,'sqeuclidean')/(2*1.25**2))])
        return np.concatenate([f*(g==k)[:,None] for k in range(nc)],axis=1)
    gh=geo(u,ix);gq=geo(v,iq)
    def des(z,c,geo,t):
        priv=(t.seller_type.eq('private')&t.price_firm.eq(0)).to_numpy(float)
        return np.c_[np.ones(len(z)),z,c*.8,.65*np.maximum(z[:,:16],0),.5*np.maximum(-z[:,:16],0),
           .6*z[:,:12]*priv[:,None],.7*geo,.6*geo*priv[:,None]]
    def profile(t):
        age=(2019-t.reg_year.to_numpy(float)-10)/8;lp=(normalize(t)-11)/1.
        dealer=t.seller_type.eq('dealer').to_numpy(float);firm=t.price_firm.to_numpy(float)
        return np.c_[np.ones(len(t)),np.clip(age,-2,2),np.clip(lp,-2,2),dealer,firm,t.first_owner,t.service_history.eq('oui')]
    X,V=des(a,ca,gh,tr),des(b,cb,gq,q)
    A,B=np.c_[a,ca,gh],np.c_[b,cb,gq]
    return X,V,A,B,profile(tr),profile(q)
def probs(X,V,A,B,k,known):
    # two complementary estimators of mileage distribution given observed covariates
    lr=LogisticRegression(C=.12,max_iter=300,solver='lbfgs').fit(X[known],k[known])
    hgb=HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=13,min_samples_leaf=25,l2_regularization=9,learning_rate=.06,random_state=101).fit(A[known],k[known])
    def extend(p,cl):
        z=np.full((len(p),K),1e-5);z[:,cl]=p;return z/z.sum(1)[:,None]
    return .55*extend(lr.predict_proba(V),lr.classes_)+.45*extend(hgb.predict_proba(B),hgb.classes_)
def priors(tr,q,X,V,A,B,k,known):
    p=np.zeros((len(tr),K))
    for a,b in GroupKFold(4).split(X,groups=tr.seller_id):
        p[b]=probs(X[a],X[b],A[a],A[b],k[a],known[a])
    return p,probs(X,V,A,B,k,known)
def fit(tr,q,arrays,config,prior,priorq):
    kind,tilt,tiltreg,lam,hard=config
    X,V,A,B,L,Lq=arrays;y=tr.discount.to_numpy(float);k,known,_=classes(tr);kq,knownq,kmq=classes(q)
    miss=~known;missq=~knownq;ytr=transform(y,kind);th=transform(.35,kind)
    zero=y==0;atom=(y>0)&(y<=.3)
    n,p=X.shape;ld=L.shape[1]
    H=np.c_[L,X[:,[1,2,3,5,6,7,8,9,10,11,12]]];Hq=np.c_[Lq,V[:,[1,2,3,5,6,7,8,9,10,11,12]]]
    hd=H.shape[1]
    wt=np.where((2019-tr.reg_year>=12)|miss,hard,1.).astype(float);wt/=wt.sum()
    # Per-bin mileage curves use smooth ordinal deviations (roughness penalty).
    shapes=[(p,),(ld,K),(ld,),(p,),(ld,K),(ld,),(hd,),(K,),(ld,),(ld,K)]
    sizes=np.cumsum([0]+[int(np.prod(t)) for t in shapes])
    pen=np.ones(p);pen[0]=.01;ps=np.ones(hd);ps[0]=.02
    tpr=np.log(np.clip(prior,1e-8,1));tprq=np.log(np.clip(priorq,1e-8,1))
    def unpack(w):return [w[sizes[i]:sizes[i+1]].reshape(t) for i,t in enumerate(shapes)]
    def state(w,X,H,L,mp,lp):
        b0,d0,m0,b,d,m,g,gs,ms,T=unpack(w)
        eta=(X@b0)[:,None]+L@d0+(mp*(L@m0))[:,None]
        mu=(X@b)[:,None]+L@d+(mp*(L@m))[:,None]
        raw=(H@g)[:,None]+gs[None,:]+(mp*(L@ms))[:,None]
        sd=np.exp(np.clip(raw,-2.5,2.5))
        z=lp+tilt*(L@T);z-=logsumexp(z,axis=1)[:,None]
        return eta,mu,raw,sd,z
    def rough(a):
        d=np.diff(a,axis=-1);dd=np.zeros_like(a);dd[...,:-1]-=d;dd[...,1:]+=d
        return np.sum(d*d),2*dd
    def fun(w):
        b0,d0,m0,b,d,m,g,gs,ms,T=unpack(w)
        eta,mu,raw,sd,z=state(w,X,H,L,miss,tpr)
        q0=expit(eta);gate=np.logaddexp(0,eta);e=(ytr[:,None]-mu)/sd;h=(th-mu)/sd
        lc=log_ndtr(h);mills=np.exp(np.clip(-.5*h*h-.5*np.log(2*np.pi)-lc,-40,32))
        ll=np.where(zero[:,None],eta-gate,-gate+np.where(atom[:,None],lc,-np.log(sd)-.5*e*e-.5*np.log(2*np.pi)))
        joint=z+ll;norm=logsumexp(joint,axis=1);r=np.exp(joint-norm[:,None])
        # observed K contributes a conditional likelihood at the known class;
        # missing K marginalizes class. No learning of observed p(K|X) from y.
        r[known]=0;r[np.flatnonzero(known),k[known]]=1.
        norm[known]=ll[np.flatnonzero(known),k[known]]
        rr=r*wt[:,None];loss=-wt@norm
        dgate=rr*(q0-zero[:,None]);dm=rr*np.where(zero[:,None],0,np.where(atom[:,None],mills/sd,-e/sd))
        ds=rr*np.where(zero[:,None],0,np.where(atom[:,None],h*mills,1-e*e))*((raw>-2.5)&(raw<2.5))
        dt=tilt*wt[:,None]*miss[:,None]*(np.exp(z)-r)
        r0,g0=rough(d0);r1,g1=rough(d);r2,g2=rough(T)
        loss+=lam*(pen@b0**2+pen@b**2)+.035*np.mean(d0**2+d**2)+.022*(r0+r1)/K+.04*(m0@m0+m@m)+.08*(ps@g**2)+.04*np.mean(gs**2)+.06*(ms@ms)+tiltreg*np.mean(T**2)+.025*r2/K
        grad=[X.T@dgate.sum(1)+2*lam*pen*b0,L.T@dgate+.07*d0/(ld*K)+.022*g0/K,L.T@(miss*dgate.sum(1))+.08*m0,
              X.T@dm.sum(1)+2*lam*pen*b,L.T@dm+.07*d/(ld*K)+.022*g1/K,L.T@(miss*dm.sum(1))+.08*m,
              H.T@ds.sum(1)+.16*ps*g,ds.sum(0)+.08*gs/K,L.T@(miss*ds.sum(1))+.12*ms,
              L.T@dt+2*tiltreg*T/(ld*K)+.025*g2/K]
        return loss,np.concatenate([v.ravel() for v in grad])
    w=np.zeros(sizes[-1]);b0,d0,m0,b,d,m,g,gs,ms,T=unpack(w);b0[0]=logit(np.clip(np.mean(zero),.02,.98));b[0]=np.median(ytr[~zero]);g[0]=np.log(max(.3,np.std(ytr[~zero])))
    opt=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':320,'ftol':1e-9,'gtol':1e-5})
    def predict(mp,knownflag):
        eta,mu,raw,sd,z=state(opt.x,V,Hq,Lq,mp,tprq)
        prob=np.exp(z);prob[knownflag]=0;prob[np.flatnonzero(knownflag),kq[knownflag]]=1
        p0=expit(eta);F=np.sum(prob[:,:,None]*(p0[:,:,None]+(1-p0[:,:,None])*ndtr((transform(GRID[1:]+.05,kind)[None,None,:]-mu[:,:,None])/sd[:,:,None])),axis=1)
        return median(np.column_stack([np.sum(prob*p0,axis=1),F])),prob
    pred,prob=predict(missq,knownq)
    # artificially masked predictions: even the y predictor sees no km value
    masked,mp=predict(np.ones(len(q),bool),np.zeros(len(q),bool))
    return pred,masked,mp,{'converged':bool(opt.success),'nit':int(opt.nit),'objective':float(opt.fun),'missing_bin_posterior':prob[missq].mean(0).tolist()}

def diagnostics(tr,q,X,V,A,B,pq,mp,masked,pred):
    k,known,annual=classes(q);kt,ob,at=classes(tr);obs=np.flatnonzero(known)
    # Select masked observed cases by exogenous propensity (MAR) or by true class
    # (artificial MNAR). Selection is diagnostic only, does not train experts.
    rng=np.random.default_rng(101)
    # train propensity on reference only
    m=LogisticRegression(C=.10,max_iter=200).fit(X,~ob);prop=m.predict_proba(V)[:,1]
    masks={'all_known':known}
    masks['synthetic_MAR']=known&(rng.random(len(q))<np.minimum(.75,prop*2.0))
    masks['synthetic_MNAR_highkm']=known&(rng.random(len(q))<np.where(k>=4,.55,.12))
    freq=np.bincount(kt[ob],minlength=K).astype(float);freq/=freq.sum();centers=np.array([np.median(at[ob&(kt==j)]) for j in range(K)])
    rows=[]
    for name,mask in masks.items():
        idx=np.flatnonzero(mask)
        if not len(idx):continue
        for key,P in [('marginal',np.tile(freq,(len(q),1))),('conditional',pq),('tilted',mp)]:
            loss=-np.log(np.maximum(P[idx,k[idx]],1e-12)).mean()
            med=np.argmax(np.cumsum(P[idx],axis=1)>=.5,axis=1)
            rows.append([name,key,len(idx),loss,np.mean(abs(centers[med]-annual[idx])),np.mean(P[idx].argmax(1)==k[idx])])
    return rows

def experts(tr,q,names=None,diagnose=False):
    X,V,A,B,L,Lq=designs(tr,q);k,known,_=classes(tr);p,pq=priors(tr,q,X,V,A,B,k,known)
    out={};diags={};rows=[]
    for name in (names or CONFIGS):
        out[name],masked,mp,diags[name]=fit(tr,q,(X,V,A,B,L,Lq),CONFIGS[name],p,pq)
        if diagnose:
            for r in diagnostics(tr,q,X,V,A,B,pq,mp,masked,out[name]):rows.append([name,*r])
            diags[name]['masked_discount_mae_known']=float(abs(q.discount.to_numpy()[q.km.notna()]-masked[q.km.notna()]).mean())
            diags[name]['observed_discount_mae_known']=float(abs(q.discount.to_numpy()[q.km.notna()]-out[name][q.km.notna()]).mean())
    return out,diags,rows
def run(job):
    import json,time
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    out,diag,rows=experts(tr,q,diagnose=True)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p101_work/mnar_{s}_{f}.csv',index=False)
    pd.DataFrame(rows,columns=['config','mask','model','n','logloss','annual_km_mae','accuracy']).to_csv(ROOT/f'p101_work/masking_{s}_{f}.csv',index=False)
    (ROOT/f'p101_work/mnar_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*v)).mean(),k) for k,v in out.items()),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
