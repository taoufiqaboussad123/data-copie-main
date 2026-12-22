"""P108 coherent histogram distribution gradient boosting.
No test CSV, no external data, no identity predictors. Conditional probability
vector on ordinal bins (exact 0 and .3 atoms); train CE + integrated CDF loss.
Warm start smooth multinomial ridge, then shared multivariate regression trees.
Fixed split comparisons with P106; no selection on public score.
"""
import os, sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work','p103_work','p104_work','p105_work','p106_work']:
    sys.path.insert(0,str(ROOT/p))
import json,time,hashlib,argparse
import numpy as np,pandas as pd
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.impute import SimpleImputer
from grouped import raw, graph, GRID, median
from concurrent.futures import ProcessPoolExecutor
EDGES=np.array([0,.3,1,2,3,4,5,6,7,8,9,10,12,14,16,18,20,23,26,30,35,40,45.])
K=len(EDGES); WIDTH=np.diff(EDGES)
# Proper CRPS quadrature: exact atoms and finite ordered bins.
# A positive all-threshold weight focuses the lower region without changing
# population optimum. Here loss in discount units, lambda=.20 fixed.
W=np.diff(EDGES)
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
OUT=ROOT/'p108_work'

def features(tr,q):
    assert 'discount' not in tr and 'discount' not in q
    a,b=raw(tr,q)
    g,h=graph(tr,tr),graph(tr,q)
    a,b=np.c_[a,g],np.c_[b,h]
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    a=im.fit_transform(a);b=im.transform(b)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    s=StandardScaler().fit(a)
    u,v=np.clip(s.transform(a),-5,5),np.clip(s.transform(b),-5,5)
    # Low-dimensional core interactions in smooth warm model, not separate
    # fits in rare groups. Use raw price/age/km, presentation, geography.
    idx=[0,1,2,3,4,9,12,13,16,17,18,19,27]
    st=SplineTransformer(n_knots=4,degree=2,include_bias=False)
    su=st.fit_transform(u[:,idx]);sv=st.transform(v[:,idx])
    def design(x,sp,d):
        flag=np.c_[d.price_firm.eq(1),d.seller_type.eq('dealer'),d.km.isna()].astype(float)
        return np.c_[np.ones(len(x)),x,sp*.7,*[x[:,:28]*flag[:,j,None]*.6 for j in range(3)]]
    return a.astype('float32'),b.astype('float32'),design(u,su,tr),design(v,sv,q)

def loss_grad(L,Y,lam):
    p=softmax(L,axis=1)
    f=np.cumsum(p,axis=1)[:,:-1]; H=np.cumsum(Y,axis=1)[:,:-1]
    d=(f-H)*W
    loss=logsumexp(L,axis=1)-(Y*L).sum(1)+lam*np.sum(d*(f-H),axis=1)
    # derivative wrt p_j = sum_{k>=j} d CRPS/dF_k.
    gp=np.c_[2*np.cumsum(d[:,::-1],axis=1)[:,::-1],np.zeros(len(p))]
    dz=p*(gp-np.sum(p*gp,axis=1,keepdims=True))
    return loss,p-Y+lam*dz

def fit_warm(A,B,Y,lam):
    p=(Y.sum(0)+.5)/(len(Y)+K*.5)
    b0=np.zeros((A.shape[1],K));b0[0]=np.log(p)
    penalty=np.ones((A.shape[1],1))*.017;penalty[0]=.0001
    # Neighbor shrinkage: a 1d smooth slope profile along positive tail bins,
    # but atoms 0 and .3 have distinct parameters.
    def fg(v):
        w=v.reshape(b0.shape);l,g=loss_grad(A@w,Y,lam)
        diff=np.diff(w[:,2:],axis=1)
        smooth=.009*np.sum(diff[1:]**2)
        grad=A.T@g/len(A)+2*penalty*w
        grad[1:,2:-1]-=.018*diff[1:];grad[1:,3:]+=.018*diff[1:]
        return float(l.mean()+np.sum(penalty*w*w)+smooth),grad.ravel()
    out=minimize(fg,b0.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-8})
    w=out.x.reshape(b0.shape)
    return A@w,B@w,dict(success=bool(out.success),nit=int(out.nit),loss=float(out.fun),message=str(out.message))

def decode(L,y,cl):
    p=softmax(L,axis=1)
    # Retain exact atoms, and use empirical within-bin shape estimated only
    # in outer training. A 1.0 pseudocount uniformly smooths the shape.
    cdf=np.zeros((K,len(GRID)))
    for k,e in enumerate(EDGES):
        if k<2:cdf[k]=(GRID>=e)
        else:
            lo=EDGES[k-1];v=np.sort(y[cl==k]);uniform=np.clip((GRID-lo)/(e-lo),0,1)
            cdf[k]=(np.searchsorted(v,GRID,side='right')+uniform)/(len(v)+1)
    F=p@cdf
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-10).all()
    assert np.allclose(F[:,-1],1)
    return F

def train(A,B,Z,V,y,seed,modes=None):
    cls=np.searchsorted(EDGES,y,side='left')
    assert (cls<K).all()
    Y=np.eye(K)[cls]
    result={};info={}
    # Prespecified configs: common warm head; CE-only and CRPS-augmented
    # tree boosts. Both choose fixed 120 trees, depth 3, .11 shrinkage.
    for mode,lam in (modes or [('ce',0.),('crps',.20)]):
        L,Q,meta=fit_warm(Z,V,Y,lam)
        result['warm_'+mode]=decode(Q,y,cls);info[mode]=meta
        rng=np.random.default_rng(seed)
        norm=np.sqrt((Y.mean(0)+.025))
        for j in range(120):
            _,grad=loss_grad(L,Y,lam)
            res=-grad/norm
            # shared topology across all ordinal bins. Reference-only
            # subsampling regularizes interactions; no validation feedback.
            ii=rng.choice(len(y),int(.85*len(y)),replace=False)
            tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=38,max_features=.85,random_state=seed+j)
            tree.fit(A[ii],res[ii])
            L+=.11*tree.predict(A)/norm
            Q+=.11*tree.predict(B)/norm
        result['boost_'+mode]=decode(Q,y,cls)
    return result,info

def job(f,it,iv):
    t=time.time(); path=ROOT/'artifacts/data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages');tr,q=d.iloc[it],d.iloc[iv]
    assert not set(tr.seller_id)&set(q.seller_id)
    assert not np.intersect1d(it,iv).size
    A,B,Z,V=features(tr.drop(columns='discount'),q.drop(columns='discount'))
    F,info=train(A,B,Z,V,tr.discount.to_numpy(),108+f)
    with np.load(ROOT/f'p106_work/group_cdf_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv) and np.allclose(z['grid'],GRID)
        base=z['pool_control'].astype(float)
    ref=pd.read_csv(ROOT/'deliverables/P106/P106_grouped_oof.csv').set_index('idx').loc[iv]
    assert np.array_equal(ref.id,q.id) and np.allclose(ref.y,q.discount)
    assert np.max(abs(median(base)-ref.pool_control))<1e-4
    F.update({k+'_pool': .5*(base+F[k]) for k in list(F)})
    preds={k:median(x) for k,x in F.items()}
    o=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),fold=f,y=q.discount.to_numpy(),P106=ref.pool_control.to_numpy(),**preds))
    o.to_csv(OUT/f'group_{f}.csv',index=False)
    np.savez_compressed(OUT/f'group_cdf_{f}.npz',it=it,iv=iv,grid=GRID,**{k:x.astype('float32') for k,x in F.items()})
    info['seconds']=time.time()-t; info['feature_shape']=[list(A.shape),list(Z.shape)]
    (OUT/f'group_{f}.json').write_text(json.dumps(info,indent=2))
    print(f,round(info['seconds'],1), {k:round(abs(o.y-o[k]).mean(),6) for k in ['P106',*F]},flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--all',action='store_true');args=ap.parse_args()
    jobs=json.loads((ROOT/'deliverables/P106/group_folds.json').read_text())
    todo=[(j['fold'],np.array(j['train_idx']),np.array(j['valid_idx'])) for j in jobs if (args.all or j['fold'] in [1,3]) and not (OUT/f"group_{j['fold']}.csv").exists()]
    with ProcessPoolExecutor(max_workers=min(3,len(todo) or 1)) as ex:
        fs=[ex.submit(job,*j) for j in todo]
        for x in fs:x.result()
if __name__=='__main__':main()
