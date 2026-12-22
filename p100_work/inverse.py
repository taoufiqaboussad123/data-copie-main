"""Inverse hedonic model: P(Y|other attributes) x P(asking-price residual|Y,attributes).
Explicitly excludes asking price from prior. Price residual is independently
cross-fitted; conditional density evaluated for every discount on the legal grid.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'p99_work'))
from structural import *
from tobit import cdf
from hotspot import geom
from geofield import fit_field
from calibrate_hedonic import get_hed
from scipy.special import logsumexp

def without_price(tr,q):
    # Raw only, without asking price, price-derived variables or supervised caches.
    a,b,ca,cb=raw_design(tr,q);u,v,g,h,ga,gb=geo_basis(tr,q)
    col=[i for i in range(a.shape[1]) if i not in [4,5,25]]
    a=np.c_[a[:,col],g];b=np.c_[b[:,col],h]
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    A=im.fit_transform(a);B=im.transform(b);sc=StandardScaler().fit(A);A=np.clip(sc.transform(A),-4,4);B=np.clip(sc.transform(B),-4,4)
    # For consistency with fit_field scale columns, keep intercept and raw blocks.
    z=np.c_[np.ones(len(A)),A,ca*.8,.6*np.maximum(A[:,:18],0),.6*np.maximum(-A[:,:18],0)]
    w=np.c_[np.ones(len(B)),B,cb*.8,.6*np.maximum(B[:,:18],0),.6*np.maximum(-B[:,:18],0)]
    return z,w,np.c_[z,u*.65],np.c_[w,v*.65],np.c_[a,ca,ga],np.c_[b,cb,gb]

def ll_price(tr,q,A,B,y,r,rq,style):
    # Structured conditional mean and scale of log-price residual, with
    # shared smooth response to candidate discount and group-specific slopes.
    n=len(y);k=A.shape[1];g=len(GRID)
    p=tr.seller_type.eq('dealer').to_numpy(float);pq=q.seller_type.eq('dealer').to_numpy(float)
    f=tr.price_firm.to_numpy(float);fq=q.price_firm.to_numpy(float)
    m=tr.km.isna().to_numpy(float);mq=q.km.isna().to_numpy(float)
    def profile(X,p,f,m):return np.c_[np.ones(len(X)),p,f,m,X[:,1:4],X[:,8:12]]
    T=profile(A,p,f,m);Tq=profile(B,pq,fq,mq)
    def yy(y):
        return np.column_stack([y/10,np.sqrt(np.maximum(y,0))/3,np.maximum(y-7,0)/10,np.maximum(y-15,0)/10,y==0,y<=.3])
    S=yy(y);Sq=yy(GRID)
    def interaction(T,S):
        return np.einsum('ij,ik->ijk',T,S).reshape(len(T),-1)
    W=np.c_[A,interaction(T,S)]
    hc=[0,1,2,3,5,6,7,8,9,10,11,12]
    H=np.c_[A[:,hc],interaction(T[:,:4],S)]
    mu=np.median(r);sd=np.maximum(np.std(r),.03);pen=np.ones(W.shape[1]);pen[0]=.005;pg=np.ones(H.shape[1]);pg[0]=.01
    l1,l2=(.06,.14) if style=='stable' else (.012,.05)
    def fun(w):
        a=W@w[:W.shape[1]];raw=H@w[W.shape[1]:];z=np.exp(np.clip(raw,-4,1));e=(r-a)/z
        # Student t with 5 df stabilizes extreme price observations
        loss=np.log(z)+3*np.log1p(e*e/5);d=-6*e/(5+e*e)/z;ds=(1-6*e*e/(5+e*e))*((raw>-4)&(raw<1))
        v=w[:W.shape[1]];v2=w[W.shape[1]:]
        return loss.mean()+l1*(pen@v**2)+l2*(pg@v2**2),np.r_[W.T@d/n+2*l1*pen*v,H.T@ds/n+2*l2*pg*v2]
    w=np.zeros(W.shape[1]+H.shape[1]);w[0]=mu;w[W.shape[1]]=np.log(sd)
    o=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9})
    v=o.x[:W.shape[1]];v2=o.x[W.shape[1]:]
    loc=B@v[:k];s=B[:,hc]@v2[:len(hc)]
    loc=loc[:,None]+(Tq@v[k:].reshape(Tq.shape[1],-1))@Sq.T
    s=s[:,None]+(Tq[:,:4]@v2[len(hc):].reshape(4,-1))@Sq.T
    sd=np.exp(np.clip(s,-4,1));e=(rq[:,None]-loc)/sd
    return -np.log(sd)-3*np.log1p(e*e/5)

def experts(tr,q,H,Hq,names=None):
    y=tr.discount.to_numpy();A,B,X,V,AA,BB=without_price(tr,q)
    p0,l=gate(X,V,AA,BB,y,'log_0.12');z,l2=gate(X,V,AA,BB,y,'hgb');p0=.65*p0+.35*z;l=np.maximum(p0,.65*l+.35*l2)
    prior={}
    for kind in ['raw','asinh']:
        F=cdf(A,B,X,V,y,kind,.025)
        prior[kind]=np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F])
    F=fit_field(A,B,y,tr,q,geom(tr,q),'raw',3,.02)
    prior['ellipses']=np.column_stack([p0,p0[:,None]+(1-p0[:,None])*F])
    # Use consensus of price residuals over 9 hierarchical kernel priors.
    r=np.median(H[:,:36:4],axis=1);rq=np.median(Hq[:,:36:4],axis=1)
    out={}
    for h,F in prior.items():
        F=np.maximum.accumulate(np.clip(F,0,1),axis=1);F[:,-1]=1
        mass=np.maximum(1e-14,np.diff(np.c_[np.zeros(len(F)),F],axis=1))
        out['prior_'+h]=median(F)
        for style in ['stable','flex']:
            ll=ll_price(tr,q,A,B,y,r,rq,style)
            for w in [.5,1.]:
                post=np.log(mass)+w*ll;post=np.exp(post-logsumexp(post,axis=1)[:,None]);C=np.cumsum(post,axis=1)
                out[h+'_'+style+'_'+str(w)]=median(C)
    return out
def run(job):
    import time
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);ref=pd.read_csv(ROOT/f'deliverables/P99/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    out=experts(tr,q,H,Hq)
    a=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P99=ref.P99.to_numpy(),**out))
    a.to_csv(ROOT/f'p100_work/inverse_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(a.y-(.7*a.P99+.3*v)).mean(),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
