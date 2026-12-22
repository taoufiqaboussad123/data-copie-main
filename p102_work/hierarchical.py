"""Hierarchical residual decision calibration by crossed anonymous vehicle groups.
No seller identity feature. Groups are make/model/trim, technical, market, and
seller-type interactions; rare groups shrink to the ancestor. Fit on reference
proxy and apply corrections to P100; group feature encoder is reference-only.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from scipy import sparse
from scipy.special import expit
from sklearn.preprocessing import OneHotEncoder
from anchorcal import base_cdf
from calibration import GRID,CUTS,median
from scipy.optimize import minimize

def groups(t):
    D=t.copy()
    D['age_bin']=pd.cut(2019-D.reg_year,[0,3,6,9,12,16,40],include_lowest=True).astype(str)
    D['price_bin']=pd.cut(normalize(D),[-1,10,10.6,11.2,11.8,12.4,20],include_lowest=True).astype(str)
    D['km_missing']=D.km.isna().astype(str)
    D['regime']=D.seller_type.astype(str)+'|'+D.price_firm.astype(str)
    D['engine']=np.round(np.where(D.engine_l>10,D.engine_l/1000,D.engine_l),1).astype(str)
    D['trim']=D.version.fillna('NA').str.lower().str.replace(r'\b\d{2,3}\s*(?:bhp|hp)\b','',regex=True).str.replace(r'[^a-z0-9]+',' ',regex=True).str.strip()
    D['option_count']=D.filter(regex='^opt_').sum(1).astype(int).astype(str)
    keys=[
    ['make'],['make','model'],['make','model','trim'],['city'],['body_type'],['color'],['origin'],['fuel','gearbox','engine'],
    ['make','regime'],['make','model','regime'],['make','model','age_bin'],['make','model','km_missing'],
    ['body_type','fuel','gearbox','age_bin'],['regime','age_bin','price_bin'],['regime','age_bin','km_missing'],['regime','city','km_missing'],
    ['regime','engine','age_bin'],['regime','city','age_bin'],['origin','regime','age_bin'],['option_count','age_bin','regime'],
    ['color','body_type','regime'],['regime','post_month','city']]
    U={}
    for cols in keys:U['/'.join(cols)]=D[cols].fillna('NA').astype(str).agg('|'.join,axis=1)
    return pd.DataFrame(U)
def matrix(tr,q):
    a=groups(tr);b=groups(q)
    # a category must recur in at least three reference rows; min frequency
    # pooling avoids estimating a separate random effect for any rare row.
    arrays=[];arraysq=[]
    for c in a:
        freq=a[c].value_counts()
        a[c]=a[c].where(a[c].map(freq)>=3,'__rare__')
        b[c]=b[c].where(b[c].map(freq).fillna(0)>=3,'__rare__')
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=True)
        U=enc.fit_transform(a[[c]]).tocsr();V=enc.transform(b[[c]]).tocsr()
        # Explicit zero for rare fallback; no coefficient shared across rare cars.
        ra=(a[c]=='__rare__').to_numpy();rq=(b[c]=='__rare__').to_numpy()
        U=U.multiply((~ra)[:,None]);V=V.multiply((~rq)[:,None])
        arrays.append(U);arraysq.append(V)
    X=sparse.hstack([np.ones((len(tr),1)),*arrays],format='csr');V=sparse.hstack([np.ones((len(q),1)),*arraysq],format='csr')
    return X,V
def fit(tr,q,C,D,p,pq):
    y=tr.discount.to_numpy();X,V=matrix(tr,q);n,k=X.shape
    out={}
    # Direct LAD on proportional residual (smooth absolute loss on original
    # scale, not relative-error objective); EB-normal prior on group effects.
    s=np.maximum(1,1+p);sq=np.maximum(1,1+pq);z=(y-p)/s
    pen=np.ones(k);pen[0]=.1
    for lam in [.004,.015,.06]:
        def obj(w):
            r=z-X@w;g=np.sqrt(r*r+.06**2)
            return (s@g)/s.sum()+lam*(pen@w**2),-X.T@(s*r/g)/s.sum()+2*lam*pen*w
        w=minimize(obj,np.zeros(k),jac=True,method='L-BFGS-B',options={'maxiter':150}).x
        out[f'lad_{lam}']=np.maximum(0,pq+sq*(V@w))
    ix=np.array([np.argmin(abs(GRID-v)) for v in CUTS])
    U=base_cdf(C,p,'atom')[:,ix];Z=base_cdf(D,pq,'atom')
    Y=(y[:,None]<=CUTS).astype(float);W=.25+1.5*np.exp(-abs(U)*.8);W[:,:2]*=1.6;W/=W.sum()
    H=np.c_[np.ones(len(CUTS)),np.log1p(CUTS)/2-1,CUTS==0,CUTS==.3];J=np.c_[np.ones(len(GRID)),np.log1p(GRID)/2-1,GRID==0,GRID==.3]
    for lam in [.004,.015,.06]:
        P=pen[:,None]*np.array([1,2,2,2])[None,:]
        def obj(w):
            w=w.reshape(k,4);eta=U+(X@w)@H.T;g=W*(expit(eta)-Y)
            return np.sum(W*(np.logaddexp(0,eta)-Y*eta))+lam*np.sum(P*w*w),(X.T@(g@H)+2*lam*P*w).ravel()
        w=minimize(obj,np.zeros(k*4),jac=True,method='L-BFGS-B',options={'maxiter':150}).x.reshape(k,4)
        out[f'cdf_{lam}']=median(np.maximum.accumulate(expit(Z+(V@w)@J.T),axis=1))
    return out
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it].reset_index(drop=True),d.iloc[iv].reset_index(drop=True)
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it)
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(q.id,ref.id)
    out=fit(tr,q,C,D,z['p100'],ref.P100.to_numpy())
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p102_work/hierarchical_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*v)).mean(),k) for k,v in out.items())[:4],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(run,[(s,f) for s in SEEDS for f in range(1,6)]))
