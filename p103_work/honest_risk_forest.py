"""P103 — honest adaptive forest for direct conditional MAE risk.
Each tree splits independent groups of sellers into structure vs leaf evaluation.
Leaf estimates never use labels employed to find that tree's partition. The
outer reference features and approximate P100 anchor inherit old inner
dependencies; this is not full P100 nested reconstruction. No test labels.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1]
for p in ['p99_work','p100_work','p101_work','p102_work']:sys.path.insert(0,str(ROOT/p))
from structural import *
from calibration import GRID,median
from scipy.special import expit
from anchorcal import base_cdf
from calibrate_hedonic import get_hed,compact
from sklearn.tree import DecisionTreeRegressor,ExtraTreeRegressor
from sklearn.impute import SimpleImputer
from concurrent.futures import ProcessPoolExecutor
# relative corrections, with action-specific saturation at zero
DELTAS=np.r_[-2.,-1.5,-1.,-.70,-.50,-.35,-.22,-.12,-.06,0.,.06,.12,.22,.35,.50,.70,1.,1.5,2.]
Q=np.r_[-3.,-2.,-1.5,-1.,-.70,-.50,-.35,-.22,-.12,-.06,0.,.06,.12,.22,.35,.50,.70,1.,1.5,2.,3.]
CUT=np.array([0,.3,1.,2.,3.,5.,8.,12.,18.,25.,35.])
def design(tr,q,C,D,M,Mq,H,Hq,F,Fq,A,B):
    a,b,ca,cb=raw_design(tr,q);_,_,ga,gb,xy,xq=geo_basis(tr,q)
    E,Eq=compact(H,M),compact(Hq,Mq)
    U=np.c_[C[:,:37],M,E,F,A,a,ca,ga,xy]
    V=np.c_[D[:,:37],Mq,Eq,Fq,B,b,cb,gb,xq]
    im=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=True)
    return im.fit_transform(U).astype(np.float32),im.transform(V).astype(np.float32)
def scale(C,p,kind):
    if kind=='relative':return np.maximum(1.,1+p)
    return np.maximum(1.5,.50*(C[:,23]-C[:,17]))
def interp_cdf(C,p,s,knots):
    f=expit(base_cdf(C,p,'atom'))
    return np.array([np.interp(p[i]+s[i]*knots,GRID,f[i],left=0.,right=1.) for i in range(len(p))])
def targets(y,p,s,C):
    acts=np.maximum(0,p[:,None]+s[:,None]*DELTAS)
    # Normalize improvement to avoid domination by the most extreme scales.
    gains=(abs(y-p)[:,None]-abs(y[:,None]-acts))/s[:,None]
    cdf=(y[:,None]<=p[:,None]+s[:,None]*Q).astype(float)
    base=interp_cdf(C,p,s,Q)
    abs_cdf=(y[:,None]<=CUT).astype(float)
    return np.c_[gains,cdf,cdf-base,abs_cdf]
def leaf_estimator(X,V,Z,groups,regime,regimeq,kind,depth,seed,trees=120):
    rng=np.random.default_rng(seed);n,d=X.shape;K=Z.shape[1]
    _,gid=np.unique(groups,return_inverse=True);G=gid.max()+1
    # separate observations for split construction and estimation; groups
    # stay intact, including large dealers.
    accum=np.zeros((len(V),K));sq=np.zeros((len(V),K));ss=np.zeros(len(V))
    ng=len(DELTAS);nq=len(Q)
    if kind=='risk':emb=Z[:,:ng]
    elif kind=='cdf':emb=Z[:,ng:ng+2*nq]
    else:emb=Z[:,ng+2*nq:]
    # equalize targets, avoid overweighting far-out relative actions
    emb=emb/np.maximum(.12,emb.std(0))[None,:]
    for k in range(trees):
        g=rng.permutation(G);split=np.zeros(G,np.int8);split[g[:int(G*.52)]]=1;split[g[int(G*.52):int(G*.92)]]=2
        build=np.flatnonzero(split[gid]==1);est=np.flatnonzero(split[gid]==2)
        if len(build)<500 or len(est)<500:continue
        cols=np.sort(rng.choice(d,min(d,85),replace=False))
        # Always include anchor-related features and observable regime.
        cols=np.unique(np.r_[cols,0:15])
        tree=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=35 if depth>=5 else 52,max_features=.8,random_state=seed+k)
        tree.fit(X[build][:,cols],emb[build])
        # Aggregate on every node from independent estimation groups, then
        # walk upward if the independent support at the local leaf is small.
        path=tree.decision_path(X[est][:,cols]);leaf=tree.apply(V[:,cols])
        cnt=np.asarray(path.sum(0)).ravel()
        sums=path.T@Z[est]
        t=tree.tree_;par=np.full(t.node_count,-1,int)
        for a,b in zip(range(t.node_count),t.children_left):
            if b>=0:par[b]=a;par[t.children_right[a]]=a
        for i in range(t.node_count):
            if cnt[i]<18 and par[i]>=0:continue
        node=leaf.copy()
        while np.any((cnt[node]<18)&(par[node]>=0)):
            mask=(cnt[node]<18)&(par[node]>=0);node[mask]=par[node[mask]]
        val=sums[node]/np.maximum(cnt[node,None],1)
        # mix with regime-specific prior from the independent leaf-estimation
        # sample, partial pooling against noise from small leaves.
        prior=np.zeros_like(val)
        for r in range(6):
            j=regime[est]==r;i=regimeq==r
            prior[i]=Z[est[j]].mean(0) if j.sum()>12 else Z[est].mean(0)
        wt=cnt[node]/(cnt[node]+15.)
        val=wt[:,None]*val+(1-wt[:,None])*prior
        accum+=val;sq+=val*val;ss+=1
    assert ss.min()>0
    return accum/ss[:,None],np.sqrt(np.maximum(0,sq/ss[:,None]-(accum/ss[:,None])**2))
def regime(d):
    return np.where(d.price_firm.eq(1),d.seller_type.eq('dealer').astype(int),2+2*d.seller_type.eq('dealer').astype(int)+d.km.isna().astype(int)).astype(int)
def predict(tr,q,C,D,X,V,pr,pq):
    y=tr.discount.to_numpy();out={}
    for kind in ['relative','tail']:
        s=scale(C,pr,kind);sq=scale(D,pq,kind);Z=targets(y,pr,s,C)
        for obj,depth in [('risk',4),('risk',6),('cdf',5)]:
            v,sd=leaf_estimator(X,V,Z,tr.seller_id.to_numpy(),regime(tr),regime(q),obj,depth,103,trees=100)
            ng=len(DELTAS);nq=len(Q);key=f'{kind}_{obj}{depth}'
            gain=v[:,:ng];spread=sd[:,:ng]
            acts=np.maximum(0,pq[:,None]+sq[:,None]*DELTAS)
            # shrink normalized gains by movement and uncertainty (not a CI)
            for pen in [0.,.07,.14]:
                cost=gain-pen*abs(acts-pq[:,None])/sq[:,None]
                idx=np.argmax(cost,axis=1)
                out[key+'_risk_'+str(pen)]=acts[np.arange(len(q)),idx]
            # absolute-risk minimizer from honest empirical conditional ranks
            F=np.maximum.accumulate(v[:,ng:ng+nq],axis=1)
            med=np.array([np.interp(.5,f,Q) for f in F]);out[key+'_resid']=np.maximum(0,pq+sq*med)
            # estimate deviations from the reference anchor relative CDF,
            # transfer only the correction to P100's query CDF.
            Fc=interp_cdf(D,pq,sq,Q)
            for w in [.5,1.]:
                z=np.maximum.accumulate(np.clip(Fc+w*v[:,ng+nq:ng+2*nq],0,1),axis=1)
                med=np.array([np.interp(.5,f,Q) for f in z])
                out[key+'_cdf_'+str(w)]=np.maximum(0,pq+sq*med)
            if obj=='cdf':
                ff=np.maximum.accumulate(v[:,ng+2*nq:],axis=1)
                out[key+'_direct']=np.array([0 if f[0]>=.5 else .3 if f[1]>=.5 else np.interp(.5,f[1:],CUT[1:]) for f in ff])
    return out
def run(job):
    s,f=job;t=time.time();d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    it,iv,C,p,D,pv,M,Mq,T4=cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=get_hed(s,f,it,iv)
    z=np.load(ROOT/f'p100_work/pressure_features_{s}_{f}.npz');assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    z=np.load(ROOT/f'p102_work/fingerprint_features_{s}_{f}.npz');assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);A,B=z['A'],z['B']
    z=np.load(ROOT/f'p101_work/anchorcal_ref_{s}_{f}.npz');assert np.array_equal(z['it'],it);pr=z['p100']
    ref=pd.read_csv(ROOT/f'deliverables/P100/oof_{s}.csv').set_index('idx').loc[iv];assert np.array_equal(ref.id,q.id)
    X,V=design(tr,q,C,D,M,Mq,H,Hq,F,Fq,A,B);out=predict(tr,q,C,D,X,V,pr,ref.P100.to_numpy())
    res=pd.DataFrame(dict(idx=iv,fold=f,y=q.discount.to_numpy(),P100=ref.P100.to_numpy(),**out));res.to_csv(ROOT/f'p103_work/forest_{s}_{f}.csv',index=False)
    print(s,f,round(time.time()-t,1),sorted((abs(res.y-(.8*res.P100+.2*z)).mean(),k) for k,z in out.items())[:5],flush=True)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--pilot',action='store_true');opt=a.parse_args()
    jobs=[(s,f) for s in SEEDS for f in range(1,6)];jobs=jobs[:2] if opt.pilot else [j for j in jobs if not (ROOT/f'p103_work/forest_{j[0]}_{j[1]}.csv').exists()]
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run,jobs))
