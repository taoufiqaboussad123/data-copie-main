"""Fully nested seller-disjoint ordinal HGB and spatial distribution residuals."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json,time
R=Path(__file__).resolve().parents[1];D=R/'p135_work';O=R/'deliverables/P135'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
s=load('p133_core',R/'p133_work/run.py');core=s.core;cal=s.cal;p=s.p
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
CUT=np.r_[0.,.3,np.arange(1.,21.),22.,25.,30.,36.,45.]
CATS=['city','make','model','fuel','gearbox','body_type','origin','color','service_history']
def designs(tr,q):
    # Input labels, IDs, and seller ID removed by caller.
    assert not {'id','seller_id','n_messages','discount'}&set(tr) and not {'id','seller_id','n_messages','discount'}&set(q)
    def raw(d):
        a=2019-d.reg_year.to_numpy(float);km=d.km.to_numpy(float);price=d.price_mad.to_numpy(float);pr=np.log(np.maximum(1,np.where(price<1000,1000*price,price)));opt=d.filter(regex='^opt_').to_numpy(float)
        e=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l);v=d.version.fillna('').astype(str)
        return np.c_[a,np.log1p(km),np.log1p(km/np.maximum(a,1)),np.isnan(km),pr,price<1000,d.price_firm,d.seller_type.eq('dealer'),d.n_photos,np.log1p(d.desc_length),d.title_length,d.first_owner,d.phone_verified,np.log1p(d.seller_n_ads),d.seller_since_months,e,d.fiscal_power,d.seats,d.doors,v.str.len(),v.eq(''),opt.sum(1),opt,d.post_month,d.ad_hour,d.ad_weekday,d.lat,d.lon]
    A,B=raw(tr),raw(q)
    def geo(d,mu,sd):
        x=(d[['lat','lon']].to_numpy(float)-mu)/sd
        return np.c_[x,np.sum(x*x,1),x[:,0]*x[:,1]]
    stat=tr.groupby('city')[['lat','lon']].agg(['mean','std'])
    def get(d):
        a=stat.reindex(d.city).to_numpy()
        return geo(d,a[:,[0,2]],np.maximum(a[:,[1,3]],.001))
    A=np.c_[A,get(tr)];B=np.c_[B,get(q)]
    n=A.shape[1];cat=[]
    for name in CATS:
        a=tr[name].fillna('NA').astype(str);b=q[name].fillna('NA').astype(str)
        if name=='model':a=tr.make.astype(str)+'|'+a;b=q.make.astype(str)+'|'+b
        cnt=a.value_counts();levels=cnt[cnt>=12].index.tolist()[:90];mapping={v:j+1 for j,v in enumerate(levels)}
        A=np.c_[A,a.map(mapping).fillna(0).to_numpy(float)];B=np.c_[B,b.map(mapping).fillna(0).to_numpy(float)];cat.append(A.shape[1]-1)
    return A.astype('float32'),B.astype('float32'),cat
def expand(A,cuts):
    return np.c_[np.repeat(A,len(cuts),axis=0),np.tile(np.log1p(cuts),len(A))].astype('float32')
def interp(F,source,target):
    return np.vstack([np.interp(target,source,r) for r in F])
def valid(F):
    assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-8).all() and F.min()>=0 and F.max()<=1
def raw(tr,q):
    clean=lambda d:d.drop(columns=['id','seller_id','discount','n_messages'],errors='ignore')
    a,b,cat=designs(clean(tr),clean(q));y=tr.discount.to_numpy()
    X=expand(a,CUT);Z=expand(b,CUT)
    weight=np.broadcast_to(np.sqrt(np.r_[np.diff(CUT),1.])[None,:],(len(a),len(CUT))).ravel()
    m=HistGradientBoostingClassifier(max_iter=125,max_leaf_nodes=15,max_depth=5,min_samples_leaf=100,learning_rate=.07,l2_regularization=12,categorical_features=cat,monotonic_cst=[0]*a.shape[1]+[1],early_stopping=False,random_state=135)
    m.fit(X,(y[:,None]<=CUT+1e-10).ravel(),sample_weight=weight)
    F=m.predict_proba(Z)[:,1].reshape(len(b),len(CUT));F[:,-1]=1.;valid(F)
    return F
def dictcdf(F):
    # Map new CDF into P110 contextual feature interface, preserving 0 and .3 atoms.
    P0=F[:,0];L=F[:,1];r=(F[:,1:]-L[:,None])/np.maximum(1-L[:,None],1e-12)
    tau=np.linspace(.10,.90,9)
    q=np.vstack([np.interp(t,v,CUT[1:]) for t,v in zip(np.broadcast_to(tau,(len(F),len(tau))),r)])
    amount=cal.median(interp(F,CUT,cal.GRID))
    return dict(p0=P0,pm=np.clip((L-P0)/np.maximum(1-P0,1e-12),0,1),q=q,amount=amount)
def context(tr,q,A,B):return cal.contextual(tr,q,dictcdf(A),dictcdf(B))
def meta(tr,q,F,G):
    a,b=context(tr,q,F,G);y=tr.discount.to_numpy();w=np.r_[np.diff(CUT),1.][None,:]*(.30+np.exp(-((F-.5)/.28)**2));w=(w/w.mean()).ravel()
    X=cal.expand(a,F,CUT);m=HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,max_depth=4,min_samples_leaf=180,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],early_stopping=False,random_state=135)
    m.fit(X,(y[:,None]<=CUT+1e-10).ravel(),sample_weight=w)
    # predicting at same grid retains monotonicity, including raw interpolation.
    ans=m.predict_proba(cal.expand(b,G,CUT))[:,1].reshape(len(q),len(CUT));ans[:,-1]=1.;valid(ans)
    return ans
def split(d,n,seed):
    for a,b in GroupKFold(n,shuffle=True,random_state=seed).split(d,groups=d.seller_id):
        assert not set(d.iloc[a].seller_id)&set(d.iloc[b].seller_id)
        yield a,b
def nested(tr,q,seed):
    F=np.full((len(tr),len(CUT)),np.nan);M=F.copy();registry=[]
    for j,(a,b) in enumerate(split(tr,3,seed)):
        t,v=tr.iloc[a],tr.iloc[b]
        inner=np.full((len(a),len(CUT)),np.nan);sub=[]
        for k,(c,d) in enumerate(split(t,2,seed+100+j)):
            inner[d]=raw(t.iloc[c],t.iloc[d]);sub.append(dict(train_idx=t.index.to_numpy()[c].tolist(),valid_idx=t.index.to_numpy()[d].tolist()))
            assert not set(t.iloc[c].seller_id)&set(v.seller_id) and not set(t.iloc[d].seller_id)&set(v.seller_id)
        valid(inner);F[b]=raw(t,v);M[b]=meta(t,v,inner,F[b])
        registry.append(dict(train_idx=t.index.tolist(),valid_idx=v.index.tolist(),subfolds=sub))
        print(seed,'inner complete',j+1,flush=True)
    G=raw(tr,q);Q=meta(tr,q,F,G)
    valid(F);valid(M);valid(G);valid(Q)
    return F,G,M,Q,registry
def job(f):
    start=time.time();it,iv,zi,zq,ext=cal.read_archive(f);d=core.d;tr,q=d.iloc[it],d.iloc[iv];assert not set(tr.seller_id)&set(q.seller_id)
    F,G,M,Q,registry=nested(tr,q,13500+f)
    # Full raw data provenance from nested subfolds.
    (D/f'registry_{f}.json').write_text(json.dumps(registry))
    a,b=context(tr,q,F,G);Mt=interp(M,CUT,cal.CUT);Y=(tr.discount.to_numpy()[:,None]<=cal.CUT+1e-10).astype(float);res=Y-Mt
    X=s.features(tr,tr,a,a,res);Z=s.features(tr,q,a,b,res)
    W=np.r_[np.diff(cal.CUT),2.][None,:]*(.30+np.exp(-((Mt-.5)/.22)**2))
    g=s.solve(X,res,W,s.PRIOR,.0007);rr=s.regime(tr);rq=s.regime(q);c=np.tile(g,(4,1))
    for j in range(4):
        i=rr==j
        if i.sum()>=100:c[j]=s.solve(X[i],res[i],W[i],g,.002)
    delta=np.einsum('nkj,nj->nk',Z,c[rq]);meta_full=interp(Q,CUT,cal.GRID);raw_full=interp(G,CUT,cal.GRID);corrected=p.correct(meta_full,delta)
    def get(path,key):
        with np.load(R/path) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
            return z[key].astype(float)
    base=get(f'p116_work/cdf_{f}.npz','F');C=get(f'p106_work/group_cdf_{f}.npz','pool_control');old=get(f'p133_work/cdf_{f}.npz','regime_cdf')
    oldpool=.5*(old+C);transfer=p.correct(base,delta);newpool=.5*(corrected+C)
    models={'raw135':raw_full,'meta135':meta_full,'corrected135':corrected,'raw135_pool':.5*(raw_full+C),'meta135_pool':.5*(meta_full+C),'corrected135_pool':newpool,'transfer135_pool':.5*(transfer+C),'blend135':.75*oldpool+.25*corrected}
    o=pd.read_csv(R/f'p133_work/group_{f}.csv');assert np.array_equal(o.idx,iv) and np.array_equal(o.id,q.id) and np.allclose(o.y,q.discount)
    assert np.max(abs(cal.median(oldpool)-o.adaptive_regime_pool))<1e-4
    for k,v in models.items():o[k]=cal.median(v)
    o.to_csv(D/f'group_{f}.csv',index=False)
    np.savez_compressed(D/f'cdf_{f}.npz',it=it,iv=iv,grid=cal.GRID,cuts=CUT,raw_oof=F.astype('float32'),meta_oof=M.astype('float32'),raw=raw_full.astype('float32'),meta=meta_full.astype('float32'),corrected=corrected.astype('float32'),transfer=transfer.astype('float32'),delta=delta.astype('float32'))
    (D/f'fit_{f}.json').write_text(json.dumps({'global':g.tolist(),'regime':c.tolist(),'seconds':time.time()-start},indent=2))
    print(f,round(time.time()-start,1),{k:float(abs(o.y-o[k]).mean()) for k in ['nonlinear_pool','adaptive_regime_pool',*models]},flush=True)
    return o
if __name__=='__main__':
    fs=[int(x) for x in sys.argv[1:]] or [1,3]
    with ProcessPoolExecutor(max_workers=min(2,len(fs))) as ex:list(ex.map(job,fs))
