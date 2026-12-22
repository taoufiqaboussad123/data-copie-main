"""Cross-fitted structural covariate residuals: observed outcomes (not discount)
are predicted from vehicle/location context. Conditional anomalies and their
covariances provide a new signal for conditional quantiles and regime probability.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from hotspot import geom
from tobit import matrix,cdf
from calibrate_hedonic import get_hed,compact
from residual import ordinal,smooth_lad,proxies
from calibrate_transfer import weight_ord
from scipy.linalg import eigh

def targets(t):
    km=np.log1p(t.km.to_numpy(float)); opt=t[[c for c in t if c.startswith('opt_')]].to_numpy(float)
    # This list contains no sale outcomes or unavailable predictors.
    return np.column_stack([normalize(t),km,np.log1p(t.n_photos),np.log1p(t.desc_length),t.title_length,
        np.log1p(t.seller_n_ads),np.log1p(t.seller_since_months),t.first_owner,t.phone_verified,
        t.service_history.eq('oui'),t.service_history.eq('non'),t.price_firm,t.km.isna(),
        opt.sum(1),t.version.isna(),t.color.isna(),t.service_history.isna()])
def contexts(tr,q):
    a,b,ca,cb=raw_design(tr,q);u,v,ix,iq,nc=geom(tr,q)
    col=[0,8,18,19,20,21,22,23,24,26] # age/seller/technical/time/version, not outcomes.
    # opt patterns are not predictors of their own sum.
    a=a[:,col];b=b[:,col]
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);a=im.fit_transform(a);b=im.transform(b);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    cen=np.array([(x,y) for x in [-1.3,0,1.3] for y in [-1.3,0,1.3]])
    def geo(z,g):
        f=np.column_stack([z,z**2,np.exp(-cdist(z,cen,'sqeuclidean')/(2*.7**2)),np.exp(-cdist(z,cen,'sqeuclidean')/(2*1.4**2))])
        return np.concatenate([f*(g==k)[:,None] for k in range(nc)],axis=1)
    # Do not use service_history/color as context for predicting their missingness.
    cats=['make','model','body_type','fuel','gearbox','origin','city','seller_type']
    enc=OneHotEncoder(min_frequency=5,handle_unknown='ignore',sparse_output=False);ca=enc.fit_transform(tr[cats].fillna('NA').astype(str));cb=enc.transform(q[cats].fillna('NA').astype(str))
    gh=geo(u,ix);gq=geo(v,iq)
    def design(a,c,gh):
        return np.c_[a,c*1.6,gh,.6*np.maximum(a[:,:2],0),.6*np.maximum(-a[:,:2],0),.65*c*a[:,0,None],.65*c*a[:,1,None]]
    return design(a,ca,gh),design(b,cb,gq),np.c_[a,ca,gh],np.c_[b,cb,gq]

def anomalies(tr,q):
    A,B,U,V=contexts(tr,q);y=targets(tr);z=targets(q);n,k=y.shape
    loc=np.nanmedian(y,axis=0);scale=np.maximum(np.nanstd(y,axis=0),.1)
    y=(y-loc)/scale;z=(z-loc)/scale
    f=[];mean=[];var=[]
    for j in range(k):
        i=np.isfinite(y[:,j]);t=y[i,j]
        # hierarchical ridge and nonlinear HGB predict an independent covariate.
        r=Ridge(alpha=22).fit(A[i],t);mu=r.predict(B);fit=r.predict(A[i])
        if j in [0,1,2,3,4,5,6,11,12,13]:
            m=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=9,min_samples_leaf=25,l2_regularization=10,learning_rate=.07,random_state=100).fit(U[i],t)
            mu=.55*mu+.45*m.predict(V);fit=.55*fit+.45*m.predict(U[i])
        r0=t-fit
        # conditional variation inferred using squared errors and ridge. Shrink to global.
        l=np.log(.2+r0*r0)
        m=Ridge(alpha=80).fit(A[i],l)
        sigma=np.sqrt(np.exp(np.clip(.6*m.predict(B)+.4*l.mean(),-2,2)))
        mean.append(mu);var.append(sigma)
    mu=np.column_stack(mean);sd=np.column_stack(var)
    R=np.clip((z-mu)/sd,-5,5);R=np.where(np.isfinite(R),R,0.)
    # Joint anomaly directions across independent types (economic, condition,
    # seller, presentation). No discount labels used in construction.
    out=np.c_[R,mu,sd,R[:,0]*R[:,1],R[:,0]*R[:,3],R[:,0]*R[:,6],
        R[:,1]*R[:,12],R[:,0]*R[:,11],R[:,2]*R[:,3],R[:,5]*R[:,6],
        np.linalg.norm(R[:,:7],axis=1),np.linalg.norm(R[:,7:],axis=1)]
    return out

def crossfit(tr,q):
    # Group-disjoint internal predictions, so residuals cannot simply be memorized.
    F=None
    for a,b in GroupKFold(4).split(tr,groups=tr.seller_id):
        v=anomalies(tr.iloc[a],tr.iloc[b])
        if F is None:F=np.zeros((len(tr),v.shape[1]))
        F[b]=v
    G=anomalies(tr,q)
    return F,G

def experts(tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,P99,r,features=None,names=None):
    y=tr.discount.to_numpy();F,Fq=features if features is not None else crossfit(tr,q)
    E=compact(H,M);Eq=compact(Hq,Mq)
    j=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    U=np.c_[C,M,N[:,j],G,E,F];V=np.c_[D,Mq,Nq[:,j],Gq,Eq,Fq]
    c=np.c_[C[:,:37],M,E,F];cq=np.c_[D[:,:37],Mq,Eq,Fq]
    X,B,A,B0,AA,BB,sa,sb=matrix(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich')
    im=SimpleImputer(strategy='median',keep_empty_features=True);s=StandardScaler();Z=np.clip(s.fit_transform(im.fit_transform(F)),-4,4);Zq=np.clip(s.transform(im.transform(Fq)),-4,4)
    aa=np.c_[A,Z*.85];bb=np.c_[B0,Zq*.85]
    p0,low=gate(aa,bb,np.c_[AA,F],np.c_[BB,Fq],y,'log_0.12')
    z,l=gate(aa,bb,np.c_[AA,F],np.c_[BB,Fq],y,'hgb');p0=.65*p0+.35*z;low=np.maximum(p0,.65*low+.35*l)
    out={}
    for kk in ['raw','sqrt','asinh']:
        out['tail_'+kk]=combine(p0,low,tail_glm(A,B0,AA,BB,y,kk,.035))
        # censored latent location model with conditional covariate anomalies
        ff=cdf(np.c_[X,Z*.85],np.c_[B,Zq*.85],A,B0,y,kk,.025)
        out['cens_'+kk]=median(np.column_stack([p0,p0[:,None]+(1-p0[:,None])*ff]))
    pr=proxies(r,tr,p)['proxy']
    for key,a,b in [('compact',c,cq),('rich',U,V)]:
        for t in ['relative','tail']:
            out[key+'_ord_'+t]=ordinal(a,y,pr,b,P99,t,1.)
            out[key+'_lad_'+t]=smooth_lad(a,y,pr,b,P99,t,.10,1.)
    return out

def run(job):
    import time
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv);H,Hq=get_hed(s,f,it,iv)
    z=np.load(ROOT/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz');assert np.array_equal(z['idx'],it);r={k:z[k] for k in z.files if k!='idx'}
    ref=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    F,Fq=crossfit(tr,q);np.savez_compressed(ROOT/f'p100_work/pressure_features_{s}_{f}.npz',it=it,iv=iv,F=F,Fq=Fq)
    out=experts(tr,q,C,p,D,pv,M,Mq,N,Nq,G,Gq,H,Hq,ref.P99.to_numpy(),r,(F,Fq))
    a=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P99=ref.P99.to_numpy(),**out))
    a.to_csv(ROOT/f'p100_work/pressure_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(a.y-(.7*a.P99+.3*v)).mean(),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
