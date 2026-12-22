"""Refit actual P103T selected cores with raw P110 distributions."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,time,json,hashlib
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'p103_work'))
import graph_varying as gv
import residual as rr
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
sys.path.insert(0,str(R/'deliverables/P110'))
from p110_fresh_cdf import knots,interval,SHA
O=R/'deliverables/P114';D=R/'p114_work'
d=pd.read_csv(R/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
assert hashlib.sha256((R/'artifacts/data/train.csv').read_bytes()).hexdigest()==SHA
SEEDS=[84471613,84471614];FOLD=1
KEYS=['p0','pm','q','lo','hi','amount']
def read_p110(s,it,iv):
    folder=R/f'p112_work/import/p110_hist_{s}_1'
    with np.load(folder/'fresh_cdf.npz',allow_pickle=False) as z:ext={k:z[k] for k in z.files}
    assert np.array_equal(ext['it'],it) and np.array_equal(ext['iv'],iv)
    levels=ext['levels'];zq={k:ext['raw_'+k] for k in KEYS};zi={k:np.full((len(it),)+v.shape[1:],np.nan) for k,v in zq.items()}
    registry=json.loads((folder/'inner_registry.json').read_text())
    m={x:j for j,x in enumerate(it)};seen=[]
    for j,obj in enumerate(registry,1):
        ia,ib=np.array(obj['train_idx']),np.array(obj['valid_idx'])
        assert np.array_equal(np.sort(np.r_[ia,ib]),it) and not set(d.iloc[ia].seller_id)&set(d.iloc[ib].seller_id)
        with np.load(folder/f'inner_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['train_idx'],ia) and np.array_equal(z['idx'],ib) and np.array_equal(z['levels'],levels)
            for k in KEYS:zi[k][[m[x] for x in ib]]=z[k]
        seen.extend(ib)
    assert np.array_equal(np.sort(seen),it) and all(np.isfinite(a).all() for a in zi.values())
    return zi,zq,levels
def newblock(tr,q,zi,zq,levels,p,pq):
    def raw(z,a):
        # All values are from raw, genuinely out-of-fold P110 on train.
        p0=z['p0'];L=p0+(1-p0)*z['pm'];qq=z['q']
        v,u=knots(z,levels)
        # PIT right-limits at *predicted* anchor, not observed label. Three fixed cuts.
        f=[interval(v,u,np.maximum(0,(1+a)*t-1))[1] for t in [.5,1.,1.5]]
        return np.c_[logit(np.clip(p0,.001,.999)),logit(np.clip(L,.001,.999)),np.log1p(qq),
                     np.log1p(qq[:,6]-qq[:,2]),np.log1p(z['amount']),(z['amount']-a)/(1+a),*[logit(np.clip(c,.001,.999)) for c in f]]
    a=raw(zi,p);b=raw(zq,pq);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    def profiles(x):
        return np.c_[x.price_firm.eq(1),x.seller_type.eq('dealer'),x.km.isna(),np.clip((2019-x.reg_year-9)/7,-2,3)].astype(float)
    def mat(a,x):return np.c_[.65*a,.25*np.einsum('ij,ik->ijk',a,profiles(x)).reshape(len(a),-1)]
    return mat(a,tr),mat(b,q)
def manifold_fit(X,y,p,V,anchor,extra=None,extraq=None):
    s=rr.scale(X,p,'relative');v=rr.scale(V,anchor,'relative');a,b=rr.design(X,V,p,anchor)
    if extra is not None:a=np.c_[a,extra];b=np.c_[b,extraq]
    z=(y-p)/s;ww=np.where(X[:,5]>0,1.,1.)*np.sqrt(s);ww/=ww.mean()
    pen=np.ones(a.shape[1]);pen[0]=.1;delta=.07;lam=.10
    def fn(beta):
        r=z-a@beta;g=np.sqrt(r*r+delta*delta)
        return np.mean(ww*g)+lam*(pen@beta**2),-a.T@(ww*r/g)/len(z)+2*lam*pen*beta
    fit=minimize(fn,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-10})
    return np.maximum(0,anchor+v*(b@fit.x)),dict(success=bool(fit.success),nit=int(fit.nit))
def read_csv(p,iv,q):
    z=pd.read_csv(p).set_index('idx').loc[iv];assert np.allclose(z.y,q.discount,rtol=0,atol=1e-12) and (z.fold==FOLD).all();return z
def route(q,plus,firm,dea,pri,forest,ridge,tree):
    f=q.price_firm.eq(1).to_numpy();p=q.seller_type.eq('private').to_numpy();m=q.km.isna().to_numpy();old=q.reg_year.le(2007).to_numpy()
    p103=np.maximum(0,plus+.3*f*(firm-plus)+.3*(~f&~p)*(dea-plus)+.3*(~f&p&~m)*(pri-plus))
    p104=np.maximum(0,p103+(~f&p&m)*(forest-p103)+.5*(old&~m)*(ridge-p103)+.5*(~f&~p&m)*(tree-p103))
    return p103,p104
def pilot(s):
    f=FOLD
    it,iv,C,p,D0,pv,M,Mq,T4=gv.cached_arrays(s,f,d);tr,q=d.iloc[it],d.iloc[iv]
    H,Hq=gv.get_hed(s,f,it,iv);E,Eq=gv.compact(H,M),gv.compact(Hq,Mq)
    with np.load(R/f'p100_work/pressure_features_{s}_{f}.npz') as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);F,Fq=z['F'],z['Fq']
    with np.load(R/f'p101_work/anchorcal_ref_{s}_{f}.npz') as z:
        assert np.array_equal(z['it'],it);pr=z['p100']
    with np.load(R/'p103_work/market_all_graph.npz') as z:G,Gq=z['train'][it],z['train'][iv]
    with np.load(R/'p103_work/market_manifold_all.npz') as z:A,B=z['train'][it],z['train'][iv]
    b=read_csv(R/f'deliverables/P104/oof_P104_{s}.csv',iv,q);assert np.array_equal(b.id,q.id)
    pq=b.P100.to_numpy();plus=b.P102_plus.to_numpy();y=tr.discount.to_numpy()
    ea=read_csv(R/f'p103_work/varying_{s}_{f}.csv',iv,q)['vary1_relative_0.06_1.0_0'].to_numpy()
    eb=read_csv(R/f'p103_work/manifold_{s}_{f}.csv',iv,q)['graph_hedonic_lad_relative'].to_numpy()
    firm=read_csv(R/f'p103_work/nested_{s}_{f}.csv',iv,q).expert_0.to_numpy()
    forest=read_csv(R/f'p103_work/forest_{s}_{f}.csv',iv,q)['relative_cdf5_risk_0.0'].to_numpy()
    risk=read_csv(R/f'p104_work/risk_{s}_{f}.csv',iv,q);ridge=risk['ridge150_0.08'].to_numpy();tree=risk['tree3_0.16'].to_numpy()
    Z,W=gv.design(tr,q,C,D0,M,Mq,E,Eq,F,Fq,G,Gq,True)
    X=np.c_[C[:,:37],M,E,F,G,A];V=np.c_[D0[:,:37],Mq,Eq,Fq,Gq,B]
    da=gv.fit(tr,q,C,D0,pr,pq,Z,W,'relative',.06,1.,False)
    pb=rr.smooth_lad(X,y,pr,V,pq,'relative',.10,1.)
    pb2,diag=manifold_fit(X,y,pr,V,pq)
    orig103,orig104=route(q,plus,firm,ea,eb,forest,ridge,tree)
    rep103,rep104=route(q,plus,firm,da,pb,forest,ridge,tree)
    err={'varying':float(max(abs(da-ea))),'manifold':float(max(abs(pb-eb))),'manifold_reimplementation':float(max(abs(pb-pb2))),'P103T_archive_route':float(max(abs(orig103-b.P103T))),'P104T_archive_route':float(max(abs(orig104-b.P103T_P104))),'P104T_refit_route':float(max(abs(rep104-b.P103T_P104)))}
    print(s,'parity',err,flush=True)
    (D/f'parity_{s}.json').write_text(json.dumps(err,indent=2))
    if max(err.values())>1e-8:raise RuntimeError('Numerical parity gate failed')
    zi,zq,levels=read_p110(s,it,iv);new,newq=newblock(tr,q,zi,zq,levels,pr,pq)
    aug_a=gv.fit(tr,q,C,D0,pr,pq,np.c_[Z,new],np.c_[W,newq],'relative',.06,1.,False)
    aug_b,ad=manifold_fit(X,y,pr,V,pq,new,newq)
    # Recompose the actual P104 pipeline with frozen earlier and later branches.
    ca,pa=route(q,plus,firm,aug_a,eb,forest,ridge,tree)
    cb,pb3=route(q,plus,firm,ea,aug_b,forest,ridge,tree)
    cc,pc=route(q,plus,firm,aug_a,aug_b,forest,ridge,tree)
    r=pd.DataFrame(dict(seed=s,idx=iv,id=q.id.to_numpy(),fold=f,y=q.discount.to_numpy(),seller_id=q.seller_id.to_numpy(),P104T=b.P103T_P104.to_numpy(),P103T=b.P103T.to_numpy(),varying_ctrl=da,varying_aug=aug_a,manifold_ctrl=pb,manifold_aug=aug_b,dealer_only=pa,private_only=pb3,both=pc,P103T_aug=cc))
    assert np.isfinite(r.select_dtypes('number')).all().all() and (r.both>=0).all() and (r.both<=100).all()
    r.to_csv(D/f'pilot_{s}.csv',index=False)
    print(s,'P104T',abs(r.y-r.P104T).mean(),'variant both',abs(r.y-r.both).mean(),'manifold',diag,ad,flush=True)
    return r
def ci(r,g):
    z=r[['idx','seller_id']].copy();z['gain']=np.asarray(g)
    z=z.groupby(['idx','seller_id'],as_index=False).gain.mean().groupby('seller_id').gain.agg(['sum','size'])
    a=z['sum'].to_numpy();n=z['size'].to_numpy();rg=np.random.default_rng(114000);vals=[]
    for _ in range(50):
        i=rg.integers(0,len(a),(100,len(a)));vals.extend(a[i].sum(1)/n[i].sum(1))
    return np.quantile(vals,[.025,.975])
if __name__=='__main__':
    r=pd.concat([pilot(s) for s in SEEDS],ignore_index=True);r.to_csv(O/'P114_OOF.csv',index=False)
    rows=[];seg=[]
    for s,z in [('pooled',r),*list(r.groupby('seed'))]:
        for m in ['dealer_only','private_only','both']:
            g=abs(z.y-z.P104T)-abs(z.y-z[m]);l,h=ci(z,g)
            rows.append(dict(scope=s,model=m,n=len(z),n_unique=z.idx.nunique(),mae=abs(z.y-z[m]).mean(),control=abs(z.y-z.P104T).mean(),gain=g.mean(),ci_lo=l,ci_hi=h))
        q=d.iloc[z.idx.to_numpy()].reset_index(drop=True);f=q.price_firm.eq(1).to_numpy();p=q.seller_type.eq('private').to_numpy();m=q.km.isna().to_numpy()
        for label,mask,m0,m1 in [('dealer_flex',~f&~p,'varying_ctrl','varying_aug'),('private_known',~f&p&~m,'manifold_ctrl','manifold_aug'),('firm',f,'P104T','P104T'),('missing',m,'P104T','P104T'),('old_known',q.reg_year.le(2007).to_numpy()&~m,'P104T','P104T')]:
            a=z.iloc[np.flatnonzero(mask)]
            seg.append(dict(scope=s,segment=label,n=len(a),expert_control=abs(a.y-a[m0]).mean(),expert_aug=abs(a.y-a[m1]).mean(),P104T=abs(a.y-a.P104T).mean(),both=abs(a.y-a.both).mean(),gain=(abs(a.y-a.P104T)-abs(a.y-a.both)).mean()))
    print(pd.DataFrame(rows).to_string(index=False));pd.DataFrame(rows).to_csv(O/'P114_RESULTS.csv',index=False)
    print(pd.DataFrame(seg).to_string(index=False));pd.DataFrame(seg).to_csv(O/'P114_SEGMENTS.csv',index=False)
