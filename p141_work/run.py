"""Nonlinear continuous mileage marginalization, nested raw predictions and natural-missing calibration."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,importlib.util,json,time
R=Path(__file__).resolve().parents[1];D=R/'p141_work';O=R/'deliverables/P141'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
nn=load('p135_core',R/'p135_work/run.py');core=nn.core;cal=nn.cal
import numpy as np,pandas as pd
from scipy.special import logit,expit
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from concurrent.futures import ProcessPoolExecutor
CUT=nn.CUT
KCUT=np.array([0.,250.,800.,1600.,3000.,4500.,6500.,9000.,12000.,16000.,22000.,30000.,45000.,70000.,120000.,315000.])
TAU=(np.arange(12)+.5)/12
KEYS=['masked','point','marginal','low','high','native']
def mask(d):
    return (d.km.isna()&d.price_firm.eq(0)).to_numpy()
def clean(t):
    return t.drop(columns=['discount','id','seller_id','n_messages'],errors='ignore')
def features(t,v):
    return nn.designs(clean(t),clean(v))
def expand(X,cuts):
    return nn.expand(X,cuts)
def ordmodel(A,cat,y,cuts,weights=None,seed=141,iters=100):
    # Reference-only HGB shared across thresholds. Same raw architecture for arms.
    X=expand(A,cuts)
    ww=np.sqrt(np.r_[np.diff(np.log1p(cuts)),.1]);ww=ww/max(ww.mean(),1e-12)
    w=np.ones(len(A)) if weights is None else weights
    w=(w[:,None]*ww[None,:]).ravel()
    z=HistGradientBoostingClassifier(max_iter=iters,max_leaf_nodes=15,max_depth=5,min_samples_leaf=90,l2_regularization=12,learning_rate=.07,categorical_features=cat,monotonic_cst=[0]*A.shape[1]+[1],early_stopping=False,random_state=seed)
    z.fit(X,(y[:,None]<=cuts[None,:]+1e-10).ravel(),sample_weight=w/w.mean());return z
def pred(m,X,cuts):
    p=np.concatenate([m.predict_proba(expand(x,cuts))[:,1].reshape(len(x),len(cuts)) for x in np.array_split(X,max(1,(len(X)+511)//512)) if len(x)])
    p[:,-1]=1.;nn.valid(p);return p
def impute_features(A,km,age):
    z=A.copy();z[:,1]=np.log1p(km);z[:,2]=np.log1p(km/np.maximum(age,1));z[:,3]=0
    return z
def masked_features(A):
    z=A.copy();z[:,1:3]=np.nan;z[:,3]=1.;return z
def mileage_quantiles(P,U):
    # generalized inverse: atom at zero, interpolate positive annual mileage on log scale
    return np.vstack([np.where(U<=p[0],0,np.expm1(np.interp(U,p,np.log1p(KCUT)))) for p in P])
def raw(tr,q):
    # q includes naturally missing cases only for scoring; no query target modeled.
    A,B,cat=features(tr,q);y=tr.discount.to_numpy();known=tr.km.notna().to_numpy()
    age=2019-tr.reg_year.to_numpy(float);aq=2019-q.reg_year.to_numpy(float)
    annual=tr.km.to_numpy(float)/np.maximum(age,1)
    a,b=masked_features(A),masked_features(B)
    m=ordmodel(a[known],cat,annual[known],KCUT,seed=142,iters=110)
    P=pred(m,b,KCUT)
    # deterministic equal-probability quadrature; separate lower/higher posterior sensitivities
    km=np.minimum(315000.,mileage_quantiles(P,TAU)*np.maximum(aq[:,None],1))
    point=np.minimum(315000.,mileage_quantiles(P,np.array([.5]))[:,0]*np.maximum(aq,1))
    h=ordmodel(A[known],cat,y[known],CUT)
    mv=np.repeat(B,len(TAU),axis=0);mk=impute_features(mv,km.ravel(),np.repeat(aq,len(TAU)))
    F=pred(h,mk,CUT).reshape(len(q),len(TAU),len(CUT))
    fp=pred(h,impute_features(B,point,aq),CUT)
    mk0=ordmodel(a[known],cat,y[known],CUT);Fm=pred(mk0,b,CUT)
    wt=np.where(mask(tr),3.,1.);native=ordmodel(A,cat,y,CUT,wt);Fn=pred(native,B,CUT)
    def reweight(t):
        w=np.exp(t*(TAU-.5));w/=w.sum();return np.sum(F*w[None,:,None],axis=1)
    out={'masked':Fm,'point':fp,'marginal':F.mean(1),'low':reweight(-1.5),'high':reweight(1.5),'native':Fn}
    for x in out.values():nn.valid(x)
    return out,P,km
def context(tr,q):
    # deliberately compact & no actual mileage; all transforms reference only
    def f(t):
        age=2019-t.reg_year.to_numpy(float);price=t.price_mad.to_numpy(float);price=np.log(np.maximum(1,np.where(price<1000,price*1000,price)));e=np.where(t.engine_l>10,t.engine_l/1000,t.engine_l)
        return np.c_[age,price,t.seller_type.eq('dealer'),t.n_photos,np.log1p(t.desc_length),t.title_length,t.first_owner,t.phone_verified,np.log1p(t.seller_n_ads),t.seller_since_months,t.service_history.isna(),t.service_history.eq('oui'),e,t.fiscal_power,t.filter(regex='^opt_').sum(1)]
    im=SimpleImputer(strategy='median',keep_empty_features=True);a=im.fit_transform(f(tr));b=im.transform(f(q));s=StandardScaler().fit(a)
    return np.c_[np.ones(len(a)),np.clip(s.transform(a),-4,4)],np.c_[np.ones(len(b)),np.clip(s.transform(b),-4,4)]
def calibrate(A,B,F,G,y,branch=None,branchq=None):
    # Threshold-independent context intercept + nonnegative logit coefficients +
    # nonnegative threshold slope, guaranteeing monotonicity.
    P=logit(np.clip(F,1e-4,1-1e-4));Q=logit(np.clip(G,1e-4,1-1e-4))
    layers=[P];layersq=[Q]
    if branch is not None:layers.append(logit(np.clip(branch,1e-4,1-1e-4)));layersq.append(logit(np.clip(branchq,1e-4,1-1e-4)))
    t=np.log1p(CUT)/2;layers.append(np.broadcast_to(t,P.shape));layersq.append(np.broadcast_to(t,Q.shape));X=np.stack(layers,axis=2);V=np.stack(layersq,axis=2)
    n=A.shape[1];r=X.shape[2];Y=(y[:,None]<=CUT+1e-10).astype(float)
    W=np.r_[np.diff(CUT),1.][None,:]*(.4+np.exp(-((F-.5)/.30)**2));W/=W.sum()
    start=np.zeros(n+r);start[n]=1.;pen=np.r_[.006,np.full(n-1,.055),np.full(r,.025)]
    def calc(w):
        L=(A@w[:n])[:,None]+X@w[n:];err=W*(expit(L)-Y);v=w-start
        return float(np.sum(W*(np.logaddexp(0,L)-Y*L))+pen@(v*v)),np.r_[A.T@err.sum(1),np.einsum('nkr,nk->r',X,err)]+2*pen*v
    m=minimize(calc,start,jac=True,method='L-BFGS-B',bounds=[(None,None)]*n+[(0,3)]*r,options=dict(maxiter=200,ftol=1e-11))
    z=expit((B@m.x[:n])[:,None]+V@m.x[n:]);z[:,-1]=1.;nn.valid(z)
    return z,dict(converged=bool(m.success),slopes=m.x[n:].tolist(),objective=float(m.fun))
def get(split,s,f):
    if split=='group':
        it,iv,zi,zq,ext=cal.read_archive(f);return it,iv,zi,zq,ext['levels']
    with np.load(R/f'artifacts/research/campagne_p83_quater_reprise/fold_{s}_{f}.npz') as z:it,iv=z['train_idx'],z['idx']
    zi,zq,levels=core.read_p110(s,it,iv);return it,iv,zi,zq,levels
def job(job):
    split,s,f=job;t0=time.time();it,iv,zi,zq,levels=get(split,s,f);d=core.d;tr,q=d.iloc[it],d.iloc[iv]
    if split=='group':assert not set(tr.seller_id)&set(q.seller_id)
    a0=np.flatnonzero(mask(tr));b0=np.flatnonzero(mask(q));tt=tr.iloc[a0];qq=q.iloc[b0];y=tt.discount.to_numpy()
    assert len(a0)>300 and len(b0)>50
    raw_oof={k:np.full((len(tr),len(CUT)),np.nan) for k in KEYS};registry=[]
    for j,(a,b) in enumerate(GroupKFold(3,shuffle=True,random_state=14100+f).split(tr,groups=tr.seller_id)):
        assert not set(tr.iloc[a].seller_id)&set(tr.iloc[b].seller_id)
        sel=b[mask(tr.iloc[b])]
        if not len(sel):raise RuntimeError('No missing validation rows')
        z,_,_=raw(tr.iloc[a],tr.iloc[sel])
        for k in KEYS:raw_oof[k][sel]=z[k]
        registry.append(dict(train_idx=it[a].tolist(),valid_missing_idx=it[sel].tolist(),valid_idx=it[b].tolist()))
        print(split,s,f,'inner',j+1,flush=True)
    F={k:raw_oof[k][a0] for k in KEYS};G,P,km=raw(tr,qq)
    for z in F.values():nn.valid(z)
    i,j=cal.knots(zi,levels);p=cal.grid_fast(i,j,CUT)[a0];i,j=cal.knots(zq,levels);pq=cal.grid_fast(i,j,CUT)[b0]
    A,B=context(tt,qq);base,rep=calibrate(A,B,p,pq,y);cdf={'anchor':base};diagnostics={'anchor':rep}
    for k in KEYS:
        z,rep=calibrate(A,B,p,pq,y,F[k],G[k]);cdf['fusion_'+k]=z;diagnostics[k]=rep
    # matched standalone calibration for the four main controls
    for k in ['masked','point','marginal','native']:
        cdf['standalone_'+k],diagnostics['standalone_'+k]=calibrate(A,B,F[k],G[k],y)
    if split=='group':
        o=pd.read_csv(R/f'p133_work/group_{f}.csv');assert np.array_equal(o.idx,iv) and np.array_equal(o.id,q.id)
        o['champion']=o.adaptive_regime_pool
        with np.load(R/f'p106_work/group_cdf_{f}.npz') as z:
            assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv);C=z['pool_control'][b0].astype(float)
        with np.load(R/f'p133_work/cdf_{f}.npz') as z:
            assert np.array_equal(z['iv'],iv);old=.5*(z['regime_cdf'][b0].astype(float)+C)
    else:
        o=pd.read_csv(R/f'deliverables/P104/oof_P104_{s}.csv').set_index('idx').loc[iv].reset_index()
        assert np.array_equal(o.id,q.id) and (o.fold==f).all();o['champion']=o.P103T_P104
    assert np.allclose(o.y,q.discount);o['seller_id']=q.seller_id.to_numpy();o['missing_flex']=mask(q);o['dealer']=q.seller_type.eq('dealer').to_numpy();o['protocol']=split;o['seed']=s
    for label,z in cdf.items():
        full=nn.interp(z,CUT,cal.GRID);p0=cal.median(full);o[label]=np.nan;o.loc[b0,label]=p0;o[label+'_route']=o.champion
        o.loc[b0,label+'_route']=cal.median(.5*(old+full)) if split=='group' else .5*(o.champion.to_numpy()[b0]+p0)
    for label,z in G.items():o['raw_'+label]=np.nan;o.loc[b0,'raw_'+label]=cal.median(nn.interp(z,CUT,cal.GRID))
    tag=f'{split}_{s}_{f}';o.to_csv(D/f'{tag}.csv',index=False)
    np.savez_compressed(D/f'{tag}.npz',it=it,iv=iv,ref_missing_idx=it[a0],query_missing_idx=iv[b0],cuts=CUT,km_cuts=KCUT,km_posterior=P.astype('float32'),km_quadrature=km.astype('float32'),raw_anchor_ref=p.astype('float32'),raw_anchor_query=pq.astype('float32'),**{'ref_'+k:v.astype('float32') for k,v in F.items()},**{'query_'+k:v.astype('float32') for k,v in G.items()},**{k:v.astype('float32') for k,v in cdf.items()})
    (D/f'{tag}_registry.json').write_text(json.dumps(registry));(D/f'{tag}_fit.json').write_text(json.dumps(diagnostics,indent=2))
    z=o[o.missing_flex];print(tag,len(z),round(time.time()-t0,1),{k:float(abs(z.y-z[k]).mean()) for k in ['champion','anchor','fusion_masked','fusion_point','fusion_marginal','fusion_native','fusion_marginal_route','fusion_native_route']},flush=True)
    return o
if __name__=='__main__':
    jobs=[('group',106,f) for f in [1,3]]+[('hist',s,1) for s in core.SEEDS]
    if '--group-extension' in sys.argv:jobs=[('group',106,f) for f in [2,4,5]]
    with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(job,jobs))
