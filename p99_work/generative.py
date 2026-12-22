"""P99 latent regime classifier with generative continuous + Bernoulli mixtures.
Supervised mixture families estimated by reference class, pooled over seller/firm groups.
"""
from structural import *
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.covariance import LedoitWolf
from scipy.stats import multivariate_normal

def inputs(tr,q,C,D,M,Mq,N,Nq,H,Hq):
    from calibrate_hedonic import compact
    a,b,ca,cb=raw_design(tr,q)
    # Small latent profile: pressure on price, market value, odometer, age,
    # presentation quality, seller tenure, spatial radius.
    e=compact(H,M);eq=compact(Hq,Mq)
    _,_,ga,gb,xy,xq=geo_basis(tr,q)
    j=[0,1,2,3,4,9,12,13,16,17,18,19,27]
    A=np.c_[a[:,j],ga,e[:,[0,3,5,6,7,10]],N[:,[0,1,2,3,4,5,6,7,8,9,10]]]
    B=np.c_[b[:,j],gb,eq[:,[0,3,5,6,7,10]],Nq[:,[0,1,2,3,4,5,6,7,8,9,10]]]
    # categorical/binary profile: independent Bernoulli conditional on mixture class.
    jj=[6,7,8,10,11,14,15,25,28,29,30,31,32,33]
    K=np.nan_to_num(a[:,jj],nan=0);L=np.nan_to_num(b[:,jj],nan=0)
    im=SimpleImputer(strategy='median',keep_empty_features=True);A=im.fit_transform(A);B=im.transform(B)
    sc=StandardScaler().fit(A);A=np.clip(sc.transform(A),-4,4);B=np.clip(sc.transform(B),-4,4)
    return A,B,K,L

def log_joint(A,B,X,V,k,shrink=.15):
    # EM with continuous Gaussian covariance and Bernoulli marginals.
    n,p=A.shape;K=k
    g=GaussianMixture(K,covariance_type='diag',reg_covar=.08,n_init=2,random_state=99).fit(A)
    r=g.predict_proba(A)
    def fit(r):
        w=r.sum(0)+1e-6;pi=(w+3)/(w.sum()+3*K)
        means=(r.T@A)/w[:,None];prob=(r.T@X+2)/(w[:,None]+4)
        cov=[]
        for j in range(K):
            z=A-means[j]
            cov.append((z.T@(z*r[:,j,None]))/w[j]*(1-shrink)+np.eye(p)*(shrink+.07))
        return means,prob,cov,pi
    def score(A,X,m,prob,cov,pi):
        return np.column_stack([multivariate_normal.logpdf(A,m[j],cov[j],allow_singular=False)+X@np.log(np.clip(prob[j],.0001,.9999))+(1-X)@np.log1p(-np.clip(prob[j],.0001,.9999))+np.log(pi[j]) for j in range(K)])
    for i in range(25):
        m,prob,cov,pi=fit(r)
        v=score(A,X,m,prob,cov,pi);r=np.exp(v-logsumexp(v,axis=1)[:,None])
    m,prob,cov,pi=fit(r)
    return logsumexp(score(B,V,m,prob,cov,pi),axis=1)

def density(A,B,X,V,group,groupq,y,K):
    # Estimate class densities separately by mode but shrink to pooled likelihood.
    labels=np.where(y==0,0,np.where(y<=.3,1,2));out=[]
    for i in [0,1,2]:
        j=labels==i;score=log_joint(A[j],B,X[j],V,K,.25)
        globalp=score+np.log(j.mean())
        out.append(globalp)
        local=np.zeros(len(B))
        for g in range(4):
            j=(labels==i)&(group==g);q=groupq==g;n=j.sum()
            if n>=45:
                sc=log_joint(A[j],B[q],X[j],V[q],K if n>=100 else 1,.40)
                local[q]=np.logaddexp(np.log(n/(n+80))+sc,np.log(80/(n+80))+score[q])+np.log((n+20*(labels==i).mean())/(sum(group==g)+20))
            else:local[q]=score[q]+np.log((n+20*(labels==i).mean())/(sum(group==g)+20))
        out.append(local)
    O=np.array(out).T
    return np.column_stack([O[:,::2]-logsumexp(O[:,::2],axis=1)[:,None],O[:,1::2]-logsumexp(O[:,1::2],axis=1)[:,None]])
def run(job):
    s,f=job;d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv];N,Nq,_,_=get_transfer(s,f,it,iv);G,Gq=get_geo(s,f,it,iv)
    from calibrate_hedonic import get_hed
    H,Hq=get_hed(s,f,it,iv);y=tr.discount.to_numpy();yy=q.discount.to_numpy()
    A,B,X,V=inputs(tr,q,C,D,M,Mq,N,Nq,H,Hq)
    group=tr.price_firm.to_numpy(int)*2+tr.seller_type.eq('dealer').to_numpy(int);gq=q.price_firm.to_numpy(int)*2+q.seller_type.eq('dealer').to_numpy(int)
    train=[];test=[]
    for K in [1,2,3]:
        o=np.zeros((len(A),6))
        for i,j in GroupKFold(4).split(A,groups=tr.seller_id):o[j]=density(A[i],A[j],X[i],X[j],group[i],group[j],y[i],K)
        train.append(np.clip(o,-20,0));test.append(np.clip(density(A,B,X,V,group,gq,y,K),-20,0))
    S=np.column_stack(train);Sq=np.column_stack(test)
    D0,Dq,AA,BB,*_=design(tr,q,C,D,M,Mq,N,Nq,G,Gq,'rich')
    out={};F=tail_glm(D0,Dq,AA,BB,y,'sqrt',.045);F2=tail_glm(D0,Dq,AA,BB,y,'raw',.045)
    for k,Z,W in [('gmm',np.c_[S,A,X],np.c_[Sq,B,V]),('rich',np.c_[S,D0],np.c_[Sq,Dq])]:
        for lam in [.03,.12,.5]:
            z,l=gate(Z,W,AA,BB,y,'log_'+str(lam));key=k+'_'+str(lam)
            out['low_'+key]=l;out['zero_'+key]=z
            out[key+'_sqrt']=combine(z,l,F);out[key+'_raw']=combine(z,l,F2);out[key+'_pool']=combine(z,l,.5*F+.5*F2)
    r=pd.read_csv(ROOT/f'deliverables/P98/oof_{s}.csv').set_index('idx').loc[iv]; assert np.array_equal(q.id,r.id)
    o=pd.DataFrame(dict(idx=iv,fold=f,y=yy,P98=r.P98.to_numpy(),**out));o.to_csv(ROOT/f'p99_work/gen_{s}_{f}.csv',index=False)
    print(s,f,'best',sorted((abs(yy-(.75*r.P98+.25*v)).mean(),k) for k,v in out.items() if not k.startswith(('low_','zero_')))[:3],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
