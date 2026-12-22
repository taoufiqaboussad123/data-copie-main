"""P139: exact P110 replay gate, then genuinely nested P116 residuals.
Standalone runner for original repo. Train only; no Kaggle submission.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,sys,json,time,hashlib,platform
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits
import sklearn,scipy
CUT=np.r_[0.,.3,np.arange(.5,20.01,.5),22.,25.,30.,36.,45.]
SCALE=[.004,.008,.015,.025,.05]
PRIOR=np.array([0.,.5,0.,.5,0.,0.])
KEYS=['p0','pm','q','lo','hi','amount']
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def grid_fast(v,u,grid):
    ans=[]
    for a,b in zip(np.array_split(v,max(1,(len(v)+127)//128)),np.array_split(u,max(1,(len(u)+127)//128))):
        k=np.sum(a[:,:,None]<=grid[None,None,:],axis=1)-1
        n=a.shape[1];p=np.clip(k,0,n-1);q=np.minimum(p+1,n-1)
        x=a[np.arange(len(a))[:,None],p];y=a[np.arange(len(a))[:,None],q]
        l=b[np.arange(len(a))[:,None],p];r=b[np.arange(len(a))[:,None],q]
        h=np.divide(grid[None,:]-x,y-x,out=np.zeros_like(l),where=y>x)
        ans.append(np.where(k<0,0.,np.where(k>=n-1,1.,l+h*(r-l))))
    F=np.concatenate(ans);assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-9).all()
    return F
def expand(A,F,t):
    n,k=F.shape
    return np.c_[np.repeat(A[:,1:],k,axis=0),logit(np.clip(F.ravel(),.0001,.9999)),np.tile(np.log1p(t),n)].astype('float32')
def fit_meta(A,B,F,G,y,grid):
    Y=(y[:,None]<=CUT[None,:]+1e-10).astype(np.int8)
    w=np.r_[np.diff(CUT),2.][None,:]*(.30+np.exp(-((F-.5)/.28)**2));w=(w/w.mean()).ravel()
    X=expand(A,F,CUT);m=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,max_depth=4,min_samples_leaf=200,learning_rate=.055,l2_regularization=15,monotonic_cst=[0]*(X.shape[1]-2)+[1,1],early_stopping=False,random_state=116)
    m.fit(X,Y.ravel(),sample_weight=w)
    P=np.concatenate([m.predict_proba(expand(a,b,grid))[:,1].reshape(len(a),len(grid)) for a,b in zip(np.array_split(B,16),np.array_split(G,16)) if len(a)])
    assert np.isfinite(P).all() and (np.diff(P,axis=1)>=-1e-8).all()
    P[:,-1]=1.;return P
def features(tr,q,A,B,res):
    s=tr.seller_id.to_numpy();t=q.seller_id.to_numpy();a=tr[['lat','lon']].to_numpy(float);b=q[['lat','lon']].to_numpy(float)
    ix=[1,2,4,5,6,7,19,20,21,22,23,24,25];x=A[:,ix];z=B[:,ix];rr=[]
    for lo in range(0,len(q),128):
        sl=slice(lo,min(lo+128,len(q)));geo=cdist(b[sl],a,'sqeuclidean');g=cdist(z[sl],x,'sqeuclidean')/len(ix)
        valid=(tr.city.to_numpy()[None,:]==q.city.to_numpy()[sl,None])&(t[sl,None]!=s[None,:])
        regime=(tr.price_firm.to_numpy()[None,:]==q.price_firm.to_numpy()[sl,None])*(tr.seller_type.to_numpy()[None,:]==q.seller_type.to_numpy()[sl,None])
        w=valid*np.exp(-g/1.5)*(.25+.75*regime);wm=w.sum(1);prior=(w@res)/(wm[:,None]+6);fs=[]
        for h in SCALE:
            pp=w*np.exp(-.5*geo/h**2);n=pp.sum(1);est=(pp@res)/(n[:,None]+6);fs.append(est-prior*n[:,None]/(n[:,None]+6))
        fs.append(prior);rr.append(np.stack(fs,axis=2))
    return np.concatenate(rr)
def solve(Z,Y,W,prior,lam):
    W=W/W.sum();Q=np.einsum('nkj,nk,nkl->jl',Z,W,Z);b=np.einsum('nkj,nk,nk->j',Z,W,Y)
    def fn(x):
        d=x-prior
        return float(x@Q@x-2*b@x+lam*(d@d)),2*(Q@x-b+lam*d)
    r=minimize(fn,prior,jac=True,method='SLSQP',bounds=[(0,1.5)]*len(prior),constraints=[{'type':'ineq','fun':lambda x:2.-x.sum(),'jac':lambda x:-np.ones_like(x)}],options={'ftol':1e-12,'maxiter':150})
    assert r.success and r.x.sum()<=2+1e-8
    return r.x
def regime(q):
    return np.where(q.price_firm.eq(1),0,np.where(q.km.isna(),3,np.where(q.seller_type.eq('dealer'),2,1)))
def correction(tr,q,A,B,M,base,grid):
    Y=(tr.discount.to_numpy()[:,None]<=CUT[None,:]+1e-10).astype(float);res=Y-M
    X=features(tr,tr,A,A,res);Z=features(tr,q,A,B,res);W=np.r_[np.diff(CUT),2.][None,:]*(.30+np.exp(-((M-.5)/.22)**2))
    g=solve(X,res,W,PRIOR,.0007);c=np.tile(g,(4,1));rr=regime(tr);rq=regime(q)
    for j in range(4):
        i=rr==j
        if i.sum()>=100:c[j]=solve(X[i],res[i],W[i],g,.002)
    delta=np.einsum('nkj,nj->nk',Z,c[rq]);F=base+np.vstack([np.interp(grid,CUT,z) for z in delta])
    iso=IsotonicRegression(increasing=True,y_min=0,y_max=1);wt=np.r_[np.diff(grid),.1]
    ans=np.vstack([iso.fit_transform(grid,np.clip(x,0,1),sample_weight=wt) for x in F]);ans[:,-1]=1.
    assert np.isfinite(ans).all() and (np.diff(ans,axis=1)>=-1e-9).all()
    return ans,{'global':g.tolist(),'regime':c.tolist()}
def selftest():
    rg=np.random.default_rng(139);n=160;k=30
    a=np.r_[0.,.3,np.arange(.5,45.01,.5)]
    d=pd.DataFrame(dict(seller_id=np.arange(n),lat=33.+rg.normal(0,.02,n),lon=-7.+rg.normal(0,.02,n),city='X',price_firm=rg.integers(0,2,n),seller_type='private',km=1000.,discount=rg.choice([0.,.3,2.,8.],n)))
    A=rg.normal(size=(n,k));F=np.broadcast_to(np.linspace(.2,1,len(CUT)),(n,len(CUT))).copy()
    base=np.broadcast_to(np.linspace(.2,1,len(a)),(n,len(a))).copy()
    G,rep=correction(d.iloc[:120],d.iloc[120:],A[:120],A[120:],F[:120],base[120:],a)
    assert G.shape==(40,len(a)) and (G[:,-1]==1).all()
    # Explicit same-seller exclusion: one reference of same seller only -> zero field.
    X=features(d.iloc[:1],d.iloc[:1],A[:1],A[:1],np.ones((1,len(CUT))))
    assert not X.any()
    P=fit_meta(A[:120],A[120:],F[:120],F[120:],d.discount.to_numpy()[:120],CUT)
    assert P.shape==(40,len(CUT));print('selftest OK (synthetic math and same-seller exclusion; no LightGBM replay)',flush=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path);ap.add_argument('--archive',type=Path,help='Original P110 fresh folder with three inner NPZ and fresh_cdf.npz')
    ap.add_argument('--out',type=Path);ap.add_argument('--fold',type=int,choices=range(1,6),default=1)
    ap.add_argument('--p106-cdf',type=Path);ap.add_argument('--p116-cdf',type=Path);ap.add_argument('--p133-cdf',type=Path)
    ap.add_argument('--parity-only',action='store_true');ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:selftest();return
    if not all([args.root,args.archive,args.out]):ap.error('--root, --archive, --out required')
    root,args.archive,out=args.root.resolve(),args.archive.resolve(),args.out.resolve()
    sys.path.insert(0,str(root/'deliverables/P110'));sys.path.insert(0,str(root))
    from p110_fresh_cdf import knots,quant,contextual,GRID,median
    from research.campagne_p28 import run_executed as p28
    from research.campagne_p22 import run as p22
    import lightgbm
    p22.PARAMS['n_jobs']=4;p28.DEADLINE=float('inf')
    path=root/'data/train.csv'
    if not path.exists():path=root/'artifacts/data/train.csv'
    assert sha(path)==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    extp=args.archive/'fresh_cdf.npz';assert extp.is_file()
    with np.load(extp,allow_pickle=False) as z:ext={k:z[k] for k in z.files}
    it,iv=ext['it'],ext['iv'];assert np.array_equal(np.sort(np.r_[it,iv]),np.arange(len(d))) and not np.intersect1d(it,iv).size
    assert np.array_equal(ext['levels'],p22.LEVELS) and np.allclose(ext['grid'],GRID)
    tr,q=d.iloc[it].reset_index(drop=True),d.iloc[iv].reset_index(drop=True)
    assert not set(tr.seller_id)&set(q.seller_id),'P139 group only: outer seller overlap'
    group_manifest=root/'deliverables/P106/group_folds.json'
    obj=json.loads(group_manifest.read_text())[args.fold-1]
    assert np.array_equal(it,obj['train_idx']) and np.array_equal(iv,obj['valid_idx'])
    zq={k:ext['raw_'+k] for k in KEYS}
    expect=json.loads((args.archive/'result.json').read_text())
    assert expect['split']=='group' and expect['fold']==args.fold and expect['train_sha256']==SHA
    assert sha(Path(p28.__file__))==expect['p28_sha256'] and sha(Path(p22.__file__))==expect['p22_sha256'],'P110 source version mismatch'
    out.mkdir(parents=True,exist_ok=False)
    env=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,lightgbm=lightgbm.__version__,train_sha256=SHA,p28_sha256=sha(Path(p28.__file__)),p22_sha256=sha(Path(p22.__file__)),archive_sha256=sha(extp))
    (out/'environment.json').write_text(json.dumps(env,indent=2))
    clean=lambda x:x.drop(columns=['id','seller_id','n_messages'],errors='ignore').copy()
    def raw(a,b,seed):
        a,b=clean(a),clean(b);b['discount']=np.nan
        with threadpool_limits(limits=1):z=p28.raw(a,b,seed)
        assert set(z)==set(KEYS);v,u=knots(z,p22.LEVELS);assert np.max(abs(quant(v,u,.5)-z['amount']))<=1e-8
        return z
    def parity(z,e,label):
        err={k:float(np.max(abs(z[k]-e[k]))) for k in KEYS};assert all(np.isfinite(list(err.values())))
        report[label]=err;(out/'parity.json').write_text(json.dumps(report,indent=2))
        print(label,err,flush=True)
        if max(err.values())>1e-8:raise RuntimeError(f'P110 parity failed: {label}, do not proceed')
    report={};start=time.time()
    parity(raw(tr,q,11100+args.fold),zq,'outer')
    registry=json.loads((args.archive/'inner_registry.json').read_text())
    assert len(registry)==3
    pos={k:i for i,k in enumerate(it)};parts=[];jobs=[]
    # Same index order as P110 original code.
    for j,(a,b) in enumerate(GroupKFold(3).split(tr,groups=tr.seller_id)):
        assert np.array_equal(it[a],registry[j]['train_idx']) and np.array_equal(it[b],registry[j]['valid_idx'])
        assert not set(tr.iloc[a].seller_id)&set(tr.iloc[b].seller_id)
        with np.load(args.archive/f'inner_{j+1}.npz',allow_pickle=False) as n:
            assert np.array_equal(n['train_idx'],it[a]) and np.array_equal(n['idx'],it[b]) and np.array_equal(n['levels'],p22.LEVELS)
            z={k:n[k] for k in KEYS}
        replay=raw(tr.iloc[a],tr.iloc[b],11000+10*args.fold+j);parity(replay,z,f'inner_{j+1}')
        parts.append((b,z));jobs.append((a,b,z))
    zi=p28.combine(parts,len(tr));A,B=contextual(tr,q,zi,zq)
    v,u=knots(zi,p22.LEVELS);F=grid_fast(v,u,CUT);v,u=knots(zq,p22.LEVELS);Q=grid_fast(v,u,GRID)
    assert np.max(abs(Q-ext['F_raw']))<1e-9
    base=fit_meta(A,B,F,Q,tr.discount.to_numpy(),GRID)
    def control(path,key):
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv) and np.allclose(z['grid'],GRID)
            return z[key].astype(float)
    if args.p116_cdf:
        old=control(args.p116_cdf,'F');err=float(np.max(abs(base-old)));report['P116_float32_max']=err;(out/'parity.json').write_text(json.dumps(report,indent=2))
        if err>1e-6:raise RuntimeError('P116 CDF replay parity failed; do not proceed')
    if args.parity_only:
        (out/'status.json').write_text(json.dumps(dict(status='parity_passed_only',seconds=time.time()-start,**env),indent=2));return
    if not args.p116_cdf or not args.p106_cdf or not args.p133_cdf:raise RuntimeError('Full matched experiment requires --p116-cdf, --p106-cdf, --p133-cdf')
    C=control(args.p106_cdf,'pool_control');P133=control(args.p133_cdf,'regime_cdf')
    M=np.full((len(tr),len(CUT)),np.nan);registries=[]
    for j,(a,b,z) in enumerate(jobs):
        t,v=tr.iloc[a],tr.iloc[b];sub=[];subreg=[]
        for k,(c,e) in enumerate(GroupKFold(2).split(t,groups=t.seller_id)):
            assert not set(t.iloc[c].seller_id)&set(t.iloc[e].seller_id) and not set(t.seller_id)&set(v.seller_id)
            zc=raw(t.iloc[c],t.iloc[e],13900+args.fold*100+j*10+k)
            sub.append((e,zc));subreg.append(dict(train_idx=it[a[c]].tolist(),valid_idx=it[a[e]].tolist()))
            np.savez_compressed(out/f'sub_{j+1}_{k+1}.npz',train_idx=it[a[c]],idx=it[a[e]],levels=p22.LEVELS,**zc)
            print('nested',j+1,k+1,'seconds',round(time.time()-start,1),flush=True)
        Z=p28.combine(sub,len(t));U,V=contextual(t,v,Z,z);k,l=knots(Z,p22.LEVELS);f=grid_fast(k,l,CUT);k,l=knots(z,p22.LEVELS);g=grid_fast(k,l,CUT)
        M[b]=fit_meta(U,V,f,g,t.discount.to_numpy(),CUT)
        registries.append(dict(train_idx=it[a].tolist(),valid_idx=it[b].tolist(),subfolds=subreg))
    assert np.isfinite(M).all() and (np.diff(M,axis=1)>=-1e-8).all()
    # Outer CDF base replay and fitted field; all labels are from the reference.
    P,coef=correction(tr,q,A,B,M,base,GRID)
    result=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),fold=args.fold,y=q.discount.to_numpy(),P116=median(.5*(base+C)),P133=median(.5*(P133+C)),P139=median(.5*(P+C))))
    result.to_csv(out/'oof.csv',index=False);np.savez_compressed(out/'cdf.npz',it=it,iv=iv,grid=GRID,cuts=CUT,meta_oof=M.astype('float32'),base=base.astype('float32'),corrected=P.astype('float32'))
    (out/'nested_registry.json').write_text(json.dumps(registries));(out/'result.json').write_text(json.dumps(dict(status='complete',seconds=time.time()-start,mae={k:float(abs(result.y-result[k]).mean()) for k in ['P116','P133','P139']},coef=coef,parity=report),indent=2))
    print((out/'result.json').read_text(),flush=True)
if __name__=='__main__':main()
