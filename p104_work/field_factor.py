"""P104 low-rank field interaction model. Joint geometry, vehicle, market and
seller behavioral fields with soft MAE residual objective or CDF correction.
Factorized pair interactions share a rank across fields instead of independently
estimating thousands of sparse interaction coefficients. No test labels.
Historical anchor proxy used only in reference; not an exact P103 reconstruction.
"""
import os,sys,time,itertools
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from calibrate_hedonic import get_hed,compact
from anchorcal import base_cdf
from calibration import CUTS,GRID,median
from sklearn.decomposition import PCA
def stand(a,b):
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
    a=im.fit_transform(a);b=im.transform(b);s=StandardScaler().fit(a)
    return np.clip(s.transform(a),-4,4),np.clip(s.transform(b),-4,4)
def fields(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A=None,B=None):
    E,Eq=compact(H,M),compact(Hq,Mq)
    r,s,ca,cb=raw_design(tr,q);gs,gt,ga,gb,xy,xq=geo_basis(tr,q)
    # economic context/technical/presentation blocks. categorical columns kept
    # in original scaled one-hot to shrink rare categories rather than amplify.
    v=np.r_[0:7,18:22,25:28,34:r.shape[1]]
    z=np.r_[7:18,22:25,28:34]
    x,y=stand(r[:,v],s[:,v]);X,Y=stand(r[:,z],s[:,z])
    market,Mq1=stand(np.c_[M,E,F,G],np.c_[Mq,Eq,Fq,Gq])
    p=PCA(n_components=24,random_state=104).fit(market)
    m=p.transform(market)/np.maximum(p.explained_variance_**.5,.15);mq=p.transform(Mq1)/np.maximum(p.explained_variance_**.5,.15)
    # Compact historical features as a separate predictive field
    c,d=stand(C[:,:37],D[:,:37])
    opt=lambda x: np.c_[x,.5*np.maximum(x[:,:10],0),.5*np.minimum(x[:,:10],0)]
    # ten city-local blocks, broad radial and linear profiles
    cen=np.array([(i,j) for i in [-1.4,0,1.4] for j in [-1.4,0,1.4]])
    def loc(df,xy,cities):
        v=np.c_[xy,(xy**2).sum(1),np.exp(-cdist(xy,cen,'sqeuclidean')/1.2)]
        return np.c_[v,np.concatenate([v*(df.city.to_numpy()==k)[:,None] for k in cities],axis=1)]
    city=sorted(tr.city.unique());g=loc(tr,xy,city);h=loc(q,xq,city)
    U=[np.c_[opt(x),ca*.8],np.c_[opt(X)],np.c_[m,market[:,:15]],g,c]
    V=[np.c_[opt(y),cb*.8],np.c_[opt(Y)],np.c_[mq,Mq1[:,:15]],h,d]
    if A is not None:
        a,b=stand(A,B);pca=PCA(n_components=18,random_state=104).fit(a)
        U.append(pca.transform(a)/np.maximum(pca.explained_variance_**.5,.15))
        V.append(pca.transform(b)/np.maximum(pca.explained_variance_**.5,.15))
    # scale group blocks by RMS dimensionality, preventing large onehot and
    # redundant features from dominating the interactions.
    a0=np.c_[np.ones(len(tr)),*U];b0=np.c_[np.ones(len(q)),*V]
    U=[np.ascontiguousarray(a/np.sqrt(max(1,np.mean(np.sum(a*a,axis=1))/10))) for a in U]
    V=[np.ascontiguousarray(b/np.sqrt(max(1,np.mean(np.sum(a*a,axis=1))/10))) for a,b in zip([np.c_[opt(x),ca*.8],np.c_[opt(X)],np.c_[m,market[:,:15]],g,c]+([pca.transform(stand(A,B)[0])/np.maximum(pca.explained_variance_**.5,.15)] if A is not None else []),V)]
    return a0,b0,U,V
def fit(tr,q,C,D,pr,pq,des,kind,rank,lam,hard,starts=2):
    X,Q,U,V=des;y=tr.discount.to_numpy();n=len(tr);m=X.shape[1];ds=[a.shape[1] for a in U]
    pairs=list(itertools.combinations(range(len(U)),2));k=len(pairs)
    if kind=='cdf':
        idx=np.array([np.argmin(abs(GRID-v)) for v in CUTS]);base=base_cdf(C,pr,'atom')[:,idx];query=base_cdf(D,pq,'atom')
        b=np.c_[np.ones(len(CUTS)),np.log1p(CUTS)/2-1,CUTS==0,CUTS==.3];bq=np.c_[np.ones(len(GRID)),np.log1p(GRID)/2-1,GRID==0,GRID==.3]
        Y=(y[:,None]<=CUTS).astype(float);wt=(.25+1.5*np.exp(-abs(base)*.8));wt[:,:2]*=1.5
        wt*=np.where((2019-tr.reg_year>=12)|tr.km.isna(),hard,1.)[:,None];wt/=wt.sum()
        o=4
    else:
        scale=np.maximum(1,1+pr) if kind=='relative' else np.maximum(1.5,.5*(C[:,23]-C[:,17]))
        sq=np.maximum(1,1+pq) if kind=='relative' else np.maximum(1.5,.5*(D[:,23]-D[:,17]))
        Y=(y-pr)/scale;wt=scale*np.where((2019-tr.reg_year>=12)|tr.km.isna(),hard,1.);wt/=wt.sum();o=1
    sizes=np.cumsum([0,m*o]+[v*rank for v in ds]+[k*rank*o])
    pen=np.ones((m,o));pen[0]=.08
    def unpack(w):
        beta=w[:m*o].reshape(m,o);f=[w[sizes[i+1]:sizes[i+2]].reshape(ds[i],rank) for i in range(len(ds))];wout=w[sizes[-2]:].reshape(k,rank,o)
        return beta,f,wout
    def state(w,X,U):
        beta,f,W=unpack(w);L=[a@b for a,b in zip(U,f)]
        res=X@beta
        for z,(i,j) in enumerate(pairs):res+=(L[i]*L[j])@W[z]
        return res,L
    def obj(w):
        beta,f,W=unpack(w);z,L=state(w,X,U)
        if kind=='cdf':
            eta=base+z@b.T;loss=np.sum(wt*(np.logaddexp(0,eta)-Y*eta));gz=(wt*(expit(eta)-Y))@b
        else:
            e=z[:,0]-Y;v=np.sqrt(e*e+.04**2);loss=wt@v;gz=(wt*e/v)[:,None]
        grad=[X.T@gz+2*lam*pen*beta];gg=[np.zeros_like(a) for a in L];gw=[]
        # regularization on factors (shared across pairs) and pair strengths;
        # these parameters are optimized only on the outer reference.
        lf=lam*.16;lw=lam*.28
        for z,(i,j) in enumerate(pairs):
            gi=gz@W[z].T;gg[i]+=gi*L[j];gg[j]+=gi*L[i]
            gw.append((L[i]*L[j]).T@gz+2*lw*W[z])
        loss+=lam*np.sum(pen*beta**2)+lf*sum(np.sum(a*a) for a in f)+lw*np.sum(W*W)
        grad += [a.T@g+2*lf*v for a,g,v in zip(U,gg,f)];grad.append(np.array(gw))
        return loss,np.concatenate([g.ravel() for g in grad])
    fits=[]
    for i in range(starts):
        rng=np.random.default_rng(104+i);w=np.zeros(sizes[-1])
        for j,d in enumerate(ds):w[sizes[j+1]:sizes[j+2]]=rng.normal(0,.2/np.sqrt(d),d*rank)
        w[sizes[-2]:]=rng.normal(0,.25,k*rank*o)
        opt=minimize(obj,w,jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-8,'gtol':1e-5})
        fits.append(opt)
    opt=min(fits,key=lambda v:v.fun);z,_=state(opt.x,Q,V)
    if kind=='cdf':pred=median(np.maximum.accumulate(expit(query+z@bq.T),axis=1))
    else:pred=np.maximum(0,pq+sq*z[:,0])
    return pred,dict(iter=int(opt.nit),success=bool(opt.success),loss=float(opt.fun))
def experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,pr,pq,G,Gq,A=None,B=None):
    des=fields(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,A,B);out={};diag={}
    for k,r,lam,hard in [('relative',4,.045,1.),('relative',6,.025,1.),('relative',4,.045,2.5),('tail',4,.045,1.),('cdf',4,.035,1.),('cdf',4,.035,2.5)]:
        name=f'{k}_{r}_{lam}_{hard}'
        out[name],diag[name]=fit(tr,q,C,D,pr,pq,des,k,r,lam,hard,starts=2)
    return out,diag
def run(job):
    import json
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p100']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    ref=pd.read_csv(ROOT/f'deliverables/P103/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    out,diag=experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,pr,ref.P100.to_numpy(),G,Gq)
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P103=ref.INDUCTIVE.to_numpy(),P103T=ref.TRANSDUCTIVE.to_numpy(),**out));res.to_csv(ROOT/f'p104_work/factor_{s}_{f}.csv',index=False)
    (ROOT/f'p104_work/factor_{s}_{f}.json').write_text(json.dumps(diag,indent=2))
    print(s,f,round(time.time()-t,1),'base',round(abs(res.y-res.P103).mean(),5),'best',sorted((float(abs(res.y-(.7*res.P103+.3*v)).mean()),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p104_work/factor_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
