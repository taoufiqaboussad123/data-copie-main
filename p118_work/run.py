"""P118: rank-aware ordinal expert, pre-existing P99 intervention.
Two fixed historical pilots. Outer labels used only for scoring; inherited
historical feature caches are not a fully nested reconstruction.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json
R=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
core=load('p114_core',R/'p114_work/run.py')
sys.path.insert(0,str(R/'p99_work'))
import calibrate_hedonic as h
import residual as rr
import numpy as np,pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from concurrent.futures import ProcessPoolExecutor
D=R/'p118_work';O=R/'deliverables/P118'
def rank_matrix(z,levels,cuts):
    v,u=core.knots(z,levels)
    F=np.column_stack([core.interval(v,u,cuts[:,j])[1] for j in range(cuts.shape[1])])
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-10).all()
    return F
def ordinal_aug(X,y,p,V,pq,zi,zq,levels):
    Q=rr.Q;r=len(Q)
    s=rr.scale(X,p,'relative');sq=rr.scale(V,pq,'relative')
    def expand(A,a,b,z):
        cut=a[:,None]+b[:,None]*Q
        F=rank_matrix(z,levels,cut)
        c=np.tile(Q,len(A));pp=np.repeat(a,r);ss=np.repeat(b,r);t=cut.ravel()
        return np.c_[np.repeat(A,r,axis=0),pp,ss,c,t,np.log1p(np.maximum(t,0)),t>=0,t>=.3,logit(np.clip(F.ravel(),.0001,.9999))]
    Y=(y[:,None]<=p[:,None]+s[:,None]*Q).ravel()
    W=(np.ones(len(X))[:,None]*(.3+1.5*np.exp(-abs(Q)[None,:]/.5))).ravel()
    m=HistGradientBoostingClassifier(max_iter=105,max_leaf_nodes=13,min_samples_leaf=80,l2_regularization=16,learning_rate=.055,random_state=98,monotonic_cst=[0]*(X.shape[1]+2)+[1]*6)
    m.fit(expand(X,p,s,zi),Y,sample_weight=W/W.mean())
    F=m.predict_proba(expand(V,pq,sq,zq))[:,1].reshape(len(V),r)
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-7).all()
    return np.maximum(0,pq+sq*np.array([np.interp(.5,f,Q) for f in F]))
def masks(q):
    f=q.price_firm.eq(1).to_numpy();p=q.seller_type.eq('private').to_numpy();m=q.km.isna().to_numpy();o=q.reg_year.le(2007).to_numpy()
    return dict(firm=f,dealer_flex=~f&~p,private_flex_known=~f&p&~m,private_flex_missing=~f&p&m,except_private_flex_missing=~(~f&p&m),old_km_known=o&~m,old_dealer_known=o&~p&~m&~f)
def archive(path,iv,q):
    a=pd.read_csv(path).set_index('idx').loc[iv]
    assert np.allclose(a.y,q.discount,rtol=0,atol=1e-12) and (a.fold==1).all()
    if 'id' in a:assert np.array_equal(a.id,q.id)
    return a
def coef(q,rules):
    mm=masks(q)
    return 1.-sum(float(w)*mm[k] for k,_,w in rules)
def job(s):
    f=1;d=core.d
    it,iv,C,p,V,pv,M,Mq,T4=h.cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    N,Nq,_,_=h.get_transfer(s,f,it,iv);G,Gq=h.get_geo(s,f,it,iv);H,Hq=h.get_hed(s,f,it,iv)
    E,Eq=h.compact(H,M),h.compact(Hq,Mq)
    k=np.r_[np.arange(11),np.arange(11,N.shape[1],6),np.arange(12,N.shape[1],6),np.arange(13,N.shape[1],6)]
    X=np.c_[C,M,N[:,k],G,E];A=np.c_[V,Mq,Nq[:,k],Gq,Eq]
    with np.load(R/f'p97_work/refpred_v2_calibrated_{s}_{f}.npz') as z:
        assert np.array_equal(z['idx'],it);r={k:z[k] for k in z.files if k!='idx'}
    pa=rr.proxies(r,tr,p)['proxy']
    b99=archive(R/f'deliverables/P99/oof_{s}.csv',iv,q);b104=archive(R/f'deliverables/P104/oof_P104_{s}.csv',iv,q)
    pq=b99.P98.to_numpy();y=tr.discount.to_numpy()
    key='hedcal::resid_proxy_relative_1.0';old=b99[key].to_numpy()
    learn=rr.ordinal(X,y,pa,A,pq,'relative',1.)
    rules99=json.loads((R/'deliverables/P99/selection.json').read_text())['rules'];mm=masks(q)
    p99=pq+sum(w*mm[seg]*(b99[k].to_numpy()-pq) for seg,k,w in rules99);p99=np.maximum(0,p99)
    err={'expert':float(np.max(abs(learn-old))),'route99':float(np.max(abs(p99-b99.P99)))}
    print(s,'parity',err,'shape',X.shape,flush=True)
    (D/f'parity_{s}.json').write_text(json.dumps(err,indent=2))
    if max(err.values())>1e-8:raise RuntimeError('Parity gate')
    zi,zq,levels=core.read_p110(s,it,iv)
    a=ordinal_aug(X,y,pa,A,pq,zi,zq,levels)
    delta=.35*mm['except_private_flex_missing']*(a-old)
    p99a=np.maximum(0,p99+delta)
    # Freeze all other expert predictions and route weights. Coefficient of
    # each base computed from original rule weights; no downstream refit.
    rules100=json.loads((R/'deliverables/P100/selection.json').read_text())['rules']
    rules102=json.loads((R/'deliverables/P102/P102_selection.json').read_text())
    c100=coef(q,rules100);c102=coef(q,rules102['rules']+rules102['plus']['additional_rules'])
    c103=1-.3*(mm['firm']|mm['dealer_flex']|mm['private_flex_known'])
    c104=1-mm['private_flex_missing'].astype(float)-.5*mm['old_km_known']-.5*(mm['dealer_flex']&q.km.isna().to_numpy())
    assert all(np.min(c)>=0 for c in (c100,c102,c103,c104))
    # All original point predictions nonnegative, all component weights <=1.
    # Hence all downstream routes are convex and no clipping can change slope.
    p104=b104.P103T_P104.to_numpy()
    candidate=np.maximum(0,p104+(p99a-p99)*c100*c102*c103*c104)
    o=pd.DataFrame(dict(seed=s,idx=iv,id=q.id.to_numpy(),seller_id=q.seller_id.to_numpy(),y=q.discount.to_numpy(),fold=f,expert=learn,augmented=a,P99=p99,P99_aug=p99a,P104T=p104,P104T_frozen=candidate,transfer=c100*c102*c103*c104))
    o.to_csv(D/f'pilot_{s}.csv',index=False)
    print(s,{k:float(abs(o.y-o[k]).mean()) for k in ['expert','augmented','P99','P99_aug','P104T','P104T_frozen']},flush=True)
    return o
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as ex:o=pd.concat(list(ex.map(job,core.SEEDS)),ignore_index=True)
    o.to_csv(O/'P118_OOF.csv',index=False);rows=[]
    for scope,z in [('pooled',o),*list(o.groupby('seed'))]:
        for k,c in [('augmented','expert'),('P99_aug','P99'),('P104T_frozen','P104T')]:
            g=abs(z.y-z[c])-abs(z.y-z[k]);lo,hi=core.ci(z,g)
            rows.append(dict(scope=scope,model=k,control=c,n=len(z),n_unique=z.idx.nunique(),mae=abs(z.y-z[k]).mean(),control_mae=abs(z.y-z[c]).mean(),gain=g.mean(),ci_lo=lo,ci_hi=hi))
    a=pd.DataFrame(rows);a.to_csv(O/'P118_RESULTS.csv',index=False);print(a.to_string(index=False),flush=True)
