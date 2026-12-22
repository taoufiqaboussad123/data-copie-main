"""P110: NEW fresh P28-like CDF pipeline, NOT historical P83 reconstruction.
Runs only the official train.csv, in an authorized offline environment with
LightGBM and the original repository. Never changes P83 or claims parity.
Outer reference only; inner seller-disjoint raw CDF OOF for calibration.
No row/seller IDs or n_messages passed into the learner; group keys retained
ONLY in the separate registry. No test data or submission.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,sys,hashlib,json,time,platform
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
GRID=np.r_[0.,.3,np.arange(.4,45.01,.1)]
U=np.linspace(.025,.975,39)
EPS=1e-9

def knots(z,levels):
    p=z['p0']; L=p+(1-p)*z['pm']
    assert np.isfinite(np.column_stack([p,L,z['q'],z['lo'],z['hi']])).all()
    v=np.column_stack([np.zeros(len(p)),np.zeros(len(p)),np.full(len(p),.3),np.full(len(p),.3),z['lo'],z['q'],z['hi']])
    u=np.column_stack([np.zeros(len(p)),p,p,L,L,L[:,None]+(1-L[:,None])*levels,np.ones(len(p))])
    assert (np.diff(v,axis=1)>=-1e-9).all() and (np.diff(u,axis=1)>=-1e-9).all()
    return v,u

def interval(v,u,y):
    # Left/right PIT ranks correctly preserve every mass including tied tail knots.
    left=[];right=[]
    for a,b,t in zip(v,u,y):
        i=np.searchsorted(a,t,'left');j=np.searchsorted(a,t,'right')
        if i<j:l,r=b[i],b[j-1]
        elif i==0:l=r=0.
        elif i==len(a):l=r=1.
        else:l=r=b[i-1]+(b[i]-b[i-1])*(t-a[i-1])/(a[i]-a[i-1])
        left.append(l);right.append(r)
    return np.array(left),np.array(right)

def cdf_grid(v,u):
    # At duplicate knots np.interp takes right-limit; interpolate unique right
    # values only within positive-width gaps using left limit of next knot.
    return np.array([interval(np.repeat(a[None,:],len(GRID),axis=0),np.repeat(b[None,:],len(GRID),axis=0),GRID)[1] for a,b in zip(v,u)])

def quant(v,u,p):
    # Generalized inverse respecting atoms and flat CDF gaps, no interpolation over atom jumps.
    p=np.broadcast_to(p,len(v));ans=[]
    for x,z,t in zip(v,u,p):
        i=np.searchsorted(z,t,'left')
        if i==0:val=x[0]
        elif i==len(z):val=x[-1]
        elif z[i]==z[i-1]:val=x[i]
        else:val=x[i-1]+(x[i]-x[i-1])*(t-z[i-1])/(z[i]-z[i-1])
        ans.append(val)
    return np.array(ans)

def median(F):
    return np.array([0. if r[0]>=.5 else .3 if r[1]>=.5 else np.interp(.5,r[1:],GRID[1:]) for r in F])

def contextual(tr,q,zi,zq):
    def raw(d,z):
        km=d.km.to_numpy(float);age=2019-d.reg_year.to_numpy(float);p=d.price_mad.to_numpy(float);p=np.log(np.maximum(1,np.where(p<1000,p*1000,p)))
        L=z['p0']+(1-z['p0'])*z['pm'];opt=d.filter(regex='^opt_').sum(1).to_numpy()
        return np.c_[age,np.log1p(km),np.log1p(km/np.maximum(age,1)),np.isnan(km),p,d.price_firm,d.seller_type.eq('dealer'),d.n_photos,np.log1p(d.desc_length),d.title_length,
                    d.first_owner,d.phone_verified,np.log1p(d.seller_n_ads),d.seller_since_months,d.service_history.isna(),d.service_history.eq('oui'),d.version.isna(),opt,
                    z['p0'],L,z['amount'],z['q'][:,2],z['q'][:,4],z['q'][:,-3],z['q'][:,-3]-z['q'][:,2]]
    a,b=raw(tr,zi),raw(q,zq)
    # Standardized within-city coordinates, location only from train.
    geo=[];geoq=[]
    for c in sorted(tr.city.unique()):
        i=tr.city.eq(c).to_numpy();j=q.city.eq(c).to_numpy()
        t=tr[['lat','lon']].to_numpy();v=q[['lat','lon']].to_numpy();mu=t[i].mean(0);sd=np.maximum(t[i].std(0),1e-4)
        x=np.clip((t-mu)/sd,-3,3);w=np.clip((v-mu)/sd,-3,3)
        geo.append(np.c_[i,x*i[:,None],(x*x).sum(1)*i])
        geoq.append(np.c_[j,w*j[:,None],(w*w).sum(1)*j])
    a=np.c_[a,*geo];b=np.c_[b,*geoq]
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);a=im.fit_transform(a);b=im.transform(b)
    sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-4,4);b=np.clip(sc.transform(b),-4,4)
    return np.c_[np.ones(len(a)),a],np.c_[np.ones(len(b)),b]

def calibrate(A,B,left,right,lam=.035):
    # E[1{PIT<=u}|observed interval], analytically integrating randomization.
    width=right-left;assert (width>=-1e-10).all()
    target=np.where(width[:,None]>EPS,np.clip((U-left[:,None])/np.maximum(width[:,None],EPS),0,1),(left[:,None]<=U).astype(float))
    x=logit(U);n,p=A.shape
    reg=np.full(p,lam);reg[0]=lam*.05
    def objective(w):
        a=A@w[:p];s=A@w[p:];b=np.exp(np.clip(s,-2.,2.))
        z=a[:,None]+b[:,None]*x
        g=(expit(z)-target)/target.size
        loss=np.mean(np.logaddexp(0,z)-target*z)+reg@(w[:p]**2+w[p:]**2)
        grad=np.r_[A.T@g.sum(1)+2*reg*w[:p],A.T@((g@x)*b*((s>-2.)&(s<2.)))+2*reg*w[p:]]
        return float(loss),grad
    fit=minimize(objective,np.zeros(2*p),jac=True,method='L-BFGS-B',options=dict(maxiter=300,ftol=1e-10))
    a=B@fit.x[:p];b=np.exp(np.clip(B@fit.x[p:],-2.,2.))
    assert np.isfinite(a).all() and (b>0).all()
    return a,b,dict(success=bool(fit.success),nit=int(fit.nit),loss=float(fit.fun),message=str(fit.message))

def apply(F,a,b):
    g=expit(a[:,None]+b[:,None]*logit(np.clip(F,EPS,1-EPS)))
    g=np.where(F<=0,0.,np.where(F>=1,1.,g))
    assert np.min(np.diff(g,axis=1))>=-1e-10
    return g

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--split',choices=['group','historical'],default='group')
    ap.add_argument('--seed',type=int,choices=[84471613,84471614],default=84471613)
    ap.add_argument('--fold',type=int,choices=range(1,6),default=1)
    args=ap.parse_args();root=args.root.resolve();out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    path=root/'data/train.csv';assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    sys.path.insert(0,str(root))
    from research.campagne_p28 import run_executed as p28
    from research.campagne_p22 import run as p22
    import lightgbm,sklearn,scipy
    p22.PARAMS['n_jobs']=4;p28.DEADLINE=float('inf')
    f=args.fold
    if args.split=='group':
        job=json.loads((root/'deliverables/P106/group_folds.json').read_text())[f-1]
        assert job['fold']==f
        it,iv=np.array(job['train_idx']),np.array(job['valid_idx'])
        assert not set(d.iloc[it].seller_id)&set(d.iloc[iv].seller_id)
    else:
        with np.load(root/f'research/campagne_p83_quater_reprise/fold_{args.seed}_{f}.npz',allow_pickle=False) as z:
            it,iv=z['train_idx'],z['idx']
            assert np.array_equal(z['id'],d.iloc[iv].id.to_numpy(str))
    assert not np.intersect1d(it,iv).size and len(it)+len(iv)==len(d)
    tr,q=d.iloc[it].reset_index(drop=True),d.iloc[iv].reset_index(drop=True)
    # Never pass row ID or seller ID to P28. Group split uses original seller
    # only here. This consciously differs from the historical feature pipeline.
    clean=lambda x:x.drop(columns=['id','seller_id','n_messages'],errors='ignore').copy()
    def raw(a,b,seed):
        b=clean(b);b['discount']=np.nan
        assert b.discount.isna().all()
        a=clean(a)
        with threadpool_limits(limits=1):
            z=p28.raw(a,b,seed)
        assert set(z)=={'p0','pm','q','lo','hi','amount'}
        v,u=knots(z,p22.LEVELS)
        assert np.max(abs(quant(v,u,.5)-z['amount']))<=1e-8
        return z
    start=time.time();parts=[]
    registry=[]
    for i,(ia,ib) in enumerate(GroupKFold(3).split(tr,groups=tr.seller_id)):
        assert not np.intersect1d(ia,ib).size and not set(tr.iloc[ia].seller_id)&set(tr.iloc[ib].seller_id)
        z=raw(tr.iloc[ia],tr.iloc[ib],11000+10*f+i);parts.append((ib,z))
        registry.append(dict(train_idx=it[ia].tolist(),valid_idx=it[ib].tolist()))
        np.savez_compressed(out/f'inner_{i+1}.npz',train_idx=it[ia],idx=it[ib],levels=p22.LEVELS,**z)
        print('inner',i+1,'seconds',round(time.time()-start,1),flush=True)
    zi=p28.combine(parts,len(tr));zq=raw(tr,q,11100+f)
    vi,ui=knots(zi,p22.LEVELS);vq,uq=knots(zq,p22.LEVELS)
    left,right=interval(vi,ui,tr.discount.to_numpy())
    A,B=contextual(tr,q,zi,zq)
    ag,bg,cg=calibrate(A[:,:1],B[:,:1],left,right)
    ac,bc,cc=calibrate(A,B,left,right)
    base=cdf_grid(vq,uq)
    assert np.isfinite(base).all() and (np.diff(base,axis=1)>=-1e-9).all()
    Fg=apply(base,ag,bg);Fc=apply(base,ac,bc)
    pred={'fresh_raw':zq['amount'],'fresh_global':quant(vq,uq,expit(-ag/bg)),
          'fresh_context':quant(vq,uq,expit(-ac/bc)),
          'fresh_raw_context_pool':median(.5*(base+Fc))}
    if args.split=='group':
        with np.load(root/f'p106_work/group_cdf_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv) and np.allclose(z['grid'],GRID)
            F106=z['pool_control'].astype(float)
        r=pd.read_csv(root/'deliverables/P106/P106_grouped_oof.csv').set_index('idx').loc[iv]
        assert np.array_equal(r.id.to_numpy(),q.id.to_numpy()) and np.allclose(r.y,q.discount)
        assert np.max(abs(median(F106)-r.pool_control.to_numpy()))<1e-4
        pred['P106']=r.pool_control.to_numpy()
        pred['fresh_context_P106_pool']=median(.5*(F106+Fc))
    else:
        r=pd.read_csv(root/f'deliverables/P104/oof_P104_{args.seed}.csv').set_index('idx').loc[iv]
        assert np.array_equal(r.id.to_numpy(),q.id.to_numpy()) and np.allclose(r.y,q.discount) and (r.fold==f).all()
        pred['P104T']=r.P103T_P104.to_numpy()
        # POINT blend only. No historical CDF reconstructed or used.
        m=(q.km.notna()&q.reg_year.le(2007))|(q.km.isna()&q.price_firm.eq(0))
        pred['P104T_fresh_context_route']=np.where(m,.7*pred['P104T']+.3*pred['fresh_context'],pred['P104T'])
    for x in pred.values():assert np.isfinite(x).all() and (x>=0).all() and (x<=100).all()
    result=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),fold=f,y=q.discount.to_numpy(),**pred))
    result.to_csv(out/'oof.csv',index=False)
    np.savez_compressed(out/'fresh_cdf.npz',it=it,iv=iv,levels=p22.LEVELS,grid=GRID,pit_left=left,pit_right=right,a_global=ag,b_global=bg,a_context=ac,b_context=bc,F_raw=base,F_global=Fg,F_context=Fc,**{'raw_'+k:v for k,v in zq.items()})
    (out/'inner_registry.json').write_text(json.dumps(registry))
    report=dict(status='complete_new_model_not_historical_parity',split=args.split,seed=args.seed,fold=f,seconds=time.time()-start,mae={k:float(abs(result.y-v).mean()) for k,v in pred.items()},cal_global=cg,cal_context=cc,python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,lightgbm=lightgbm.__version__,p28_sha256=hashlib.sha256(Path(p28.__file__).read_bytes()).hexdigest(),p22_sha256=hashlib.sha256(Path(p22.__file__).read_bytes()).hexdigest(),train_sha256=SHA)
    (out/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
