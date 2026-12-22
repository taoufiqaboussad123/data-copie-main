"""P104 adaptive piecewise spatial field: city-level lattice interpolation with
graph total variation (fused-lasso smoothing), shared and regime-dependent
fields. Tests sharp local changes rather than Gaussian/elliptical hotspots.
Uses approximate aligned reference anchor; no query outcomes supplied.
"""
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from calibrate_hedonic import get_hed,compact
from scipy import sparse
from calibration import GRID,CUTS,median
from anchorcal import base_cdf
def lattice(tr,q,k,hard):
    # reference quantile transforms put lattice cells on comparable density
    # across ten cities, without using outcomes.
    def profile(d):
        firm=d.price_firm.to_numpy(float);dealer=d.seller_type.eq('dealer').to_numpy(float);miss=d.km.isna().to_numpy(float);age=np.clip((2019-d.reg_year.to_numpy(float)-9)/6,-2,2)
        return np.c_[np.ones(len(d)),dealer,firm,miss,age*.6,miss*(1-dealer)]
    prof,pq=profile(tr),profile(q);nc=len(sorted(tr.city.unique()));P=prof.shape[1];dim=nc*k*k*P
    A=[];B=[];rr=[];cc=[];vv=[];edge=0
    for ci,c in enumerate(sorted(tr.city.unique())):
        i=np.flatnonzero(tr.city.to_numpy()==c);j=np.flatnonzero(q.city.to_numpy()==c)
        a=tr.iloc[i][['lat','lon']].to_numpy();b=q.iloc[j][['lat','lon']].to_numpy()
        # physical coordinate scaling with empirical quantile knots
        knots=[np.quantile(a[:,l],np.linspace(.01,.99,k)) for l in range(2)]
        def weights(x,idx,pr,n):
            coords=np.column_stack([np.interp(x[:,l],knots[l],np.arange(k)) for l in range(2)])
            lo=np.minimum(np.floor(coords).astype(int),k-2);f=coords-lo
            if hard:
                lo=np.minimum(np.rint(coords).astype(int),k-1);values=[(lo[:,0],lo[:,1],np.ones(len(lo)))]
            else:
                values=[(lo[:,0]+u,lo[:,1]+v,(f[:,0] if u else 1-f[:,0])*(f[:,1] if v else 1-f[:,1])) for u in [0,1] for v in [0,1]]
            r=[];col=[];v=[]
            for x,y,w in values:
                for g in range(P):
                    r.append(idx);col.append(ci*k*k*P+g*k*k+x*k+y);v.append(w*pr[idx,g])
            return sparse.csr_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(col))),shape=(n,dim))
        A.append(weights(a,i,prof,len(tr)));B.append(weights(b,j,pq,len(q)))
        for g in range(P):
            for u in range(k):
                for v in range(k):
                    src=ci*k*k*P+g*k*k+u*k+v
                    for uu,vv_ in [(u+1,v),(u,v+1)]:
                        if uu>=k or vv_>=k:continue
                        dst=ci*k*k*P+g*k*k+uu*k+vv_
                        rr.extend([edge,edge]);cc.extend([src,dst]);vv.extend([1.,-1.]);edge+=1
    return sum(A),sum(B),sparse.csr_matrix((vv,(rr,cc)),shape=(edge,dim))
def dense(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq):
    E,Eq=compact(H,M),compact(Hq,Mq);r,s,ca,cb=raw_design(tr,q)
    imp=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
    a=imp.fit_transform(np.c_[C[:,:37],M,E,F,G,r]);b=imp.transform(np.c_[D[:,:37],Mq,Eq,Fq,Gq,s]);ss=StandardScaler().fit(a)
    return np.c_[np.ones(len(a)),np.clip(ss.transform(a),-4,4),ca*.75],np.c_[np.ones(len(b)),np.clip(ss.transform(b),-4,4),cb*.75]
def fit(tr,q,C,D,p,pq,X,V,S,T,L,kind,lam,focus):
    y=tr.discount.to_numpy();n=X.shape[1];k=S.shape[1];pen=np.ones(n);pen[0]=.05
    wt=np.where((2019-tr.reg_year>=12)|tr.km.isna(),focus,1.)
    if kind=='cdf':
        jj=np.array([np.argmin(abs(GRID-t)) for t in CUTS]);base=base_cdf(C,p,'atom')[:,jj];query=base_cdf(D,pq,'atom')
        h=np.c_[np.ones(len(CUTS)),np.log1p(CUTS)/2-1];hq=np.c_[np.ones(len(GRID)),np.log1p(GRID)/2-1]
        Y=(y[:,None]<=CUTS).astype(float);W=wt[:,None]*(.25+1.5*np.exp(-abs(base)*.8));W[:,:2]*=1.5;W/=W.sum();o=2
    else:
        s=np.maximum(1,1+p) if kind=='relative' else np.maximum(1.5,.5*(C[:,23]-C[:,17]))
        sq=np.maximum(1,1+pq) if kind=='relative' else np.maximum(1.5,.5*(D[:,23]-D[:,17]))
        Y=(y-p)/s;W=wt*s;W/=W.sum();o=1
    def obj(w):
        a=w[:n*o].reshape(n,o);b=w[n*o:].reshape(k,o);z=X@a+S@b
        if kind=='cdf':
            eta=base+z@h.T;loss=np.sum(W*(np.logaddexp(0,eta)-Y*eta));g=(W*(expit(eta)-Y))@h
        else:
            r=z[:,0]-Y;v=np.sqrt(r*r+.04**2);loss=W@v;g=(W*r/v)[:,None]
        d=L@b;u=np.sqrt(d*d+.007**2);ridge=.0035
        loss+=.085*np.sum(pen[:,None]*a*a)+ridge*np.sum(b*b)+lam*np.sum(u-.007)
        ga=X.T@g+.17*pen[:,None]*a;gb=S.T@g+2*ridge*b+lam*(L.T@(d/u))
        return loss,np.r_[ga.ravel(),gb.ravel()]
    w=minimize(obj,np.zeros((n+k)*o),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9}).x
    z=V@w[:n*o].reshape(n,o)+T@w[n*o:].reshape(k,o)
    if kind=='cdf':return median(np.maximum.accumulate(expit(query+z@hq.T),axis=1))
    return np.maximum(0,pq+sq*z[:,0])
def experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,pr,pq):
    X,V=dense(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq);out={}
    for k,hard in [(5,False),(7,True)]:
        S,T,L=lattice(tr,q,k,hard)
        for kind,lam,focus in [('relative',.0003,1.),('relative',.001,2.5),('cdf',.0003,1.),('cdf',.001,2.5)]:
            out[f'grid{k}_{int(hard)}_{kind}_{lam}_{focus}']=fit(tr,q,C,D,pr,pq,X,V,S,T,L,kind,lam,focus)
    return out
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv);z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p104_work/aligned_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p103']
    z=np.load(ROOT/f'p103_work/graph_features_{s}_{f}.npz');assert np.array_equal(z['it'],it);G,Gq=z['G'],z['Gq']
    ref=pd.read_csv(ROOT/f'deliverables/P103/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    out=experts(tr,q,C,D,M,Mq,H,Hq,F,Fq,G,Gq,pr,ref.INDUCTIVE.to_numpy())
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P103=ref.INDUCTIVE.to_numpy(),P103T=ref.TRANSDUCTIVE.to_numpy(),**out));res.to_csv(ROOT/f'p104_work/tv_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),'base',round(abs(res.y-res.P103).mean(),5),'best',sorted((float(abs(res.y-(.7*res.P103+.3*v)).mean()),k) for k,v in out.items())[:5],flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)]
    jobs=[jobs[0],jobs[5]] if a.pilot else [j for j in jobs if not (ROOT/f'p104_work/tv_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
