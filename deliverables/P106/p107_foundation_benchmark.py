"""P107 independent local foundation/boosting benchmark.

Run only on the official competition data, in a separate Python environment.
Pretrained weights require explicit confirmation that competition permits
them and their license/access conditions are satisfied. No remote inference,
no submission, no public leaderboard tuning. Test CSV is never read.
Use same group_folds.json as P106 for directly comparable raw baselines.
First try --pilot (folds 1 and 3), then all five. Historical comparison is
available via --historical-oof (fixed fold registry, not nested group CV).
Requires NumPy, pandas, scikit-learn, and selected optional local estimator.
"""
import argparse, importlib.metadata as md, inspect, json, time, hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from scipy.spatial.distance import cdist

SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
TAUS=np.r_[.01,.025,.05,np.arange(.1,1,.1),.95,.975,.99]
def raw(d):
    km=d.km.to_numpy(float);price=d.price_mad.to_numpy(float)
    p=np.log(np.maximum(1,np.where(price<1000,price*1000,price)))
    age=2019-d.reg_year.to_numpy(float)
    e=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
    v=d.version.fillna('').astype(str)
    x=pd.DataFrame(dict(age=age,price_log=p,km_log=np.log1p(km),km_year=np.log1p(km/np.maximum(age,1)),km_missing=np.isnan(km),price_small=price<1000,
        engine=e,fiscal_power=d.fiscal_power.to_numpy(),seats=d.seats.to_numpy(),doors=d.doors.to_numpy(),firm=d.price_firm.to_numpy(),
        first_owner=d.first_owner.to_numpy(),phone_verified=d.phone_verified.to_numpy(),n_photos=d.n_photos.to_numpy(),
        desc=np.log1p(d.desc_length.to_numpy()),title=d.title_length.to_numpy(),seller_n_ads=np.log1p(d.seller_n_ads.to_numpy()),
        seller_since=d.seller_since_months.to_numpy(),post_month=d.post_month.to_numpy(),hour=d.ad_hour.to_numpy(),weekday=d.ad_weekday.to_numpy(),
        latitude=d.lat.to_numpy(),longitude=d.lon.to_numpy(),version_len=v.str.len().to_numpy(),version_missing=v.eq('').to_numpy(),
        power=pd.to_numeric(v.str.extract(r'(?i)(\d{2,3})\s*(?:bhp|hp|ch|cv)\b')[0],errors='coerce').to_numpy(),
        options=d.filter(regex='^opt_').sum(1).to_numpy()))
    for c in d.filter(regex='^opt_'):x[c]=d[c].to_numpy()
    cat=d[['make','model','fuel','body_type','gearbox','city','origin','color','service_history','seller_type']].fillna('__NA__').astype(str).reset_index(drop=True)
    cat['model']=cat.make+'|'+cat.model
    return x,cat

def market(ref,q):
    # Label-free reference-only comparable statistics. No seller identity
    # predictor, no own seller in neighbor pool, no query covariate pool.
    a,ac=raw(ref);b,bc=raw(q);A=a.to_numpy(float);B=b.to_numpy(float)
    age=a.age.to_numpy();eng=a.engine.to_numpy();price=a.price_log.to_numpy();km=a.km_log.to_numpy()
    rs=ref.seller_id.to_numpy();qs=q.seller_id.to_numpy()
    xy=ref[['lat','lon']].to_numpy();xq=q[['lat','lon']].to_numpy()
    out=[]
    for start in range(0,len(q),128):
        sl=slice(start,min(start+128,len(q)))
        k=len(B[sl]);same=[bc[c].to_numpy()[sl,None]==ac[c].to_numpy()[None,:] for c in ['make','model','city','gearbox','fuel','body_type']]
        da=b.age.to_numpy()[sl,None]-age[None,:];de=b.engine.to_numpy()[sl,None]-eng[None,:];dk=b.km_log.to_numpy()[sl,None]-km[None,:]
        dist=(da/4.)**2+np.minimum((de/.7)**2,5)+3*(~same[0])+2*(~same[1])+.65*(~same[3])+.65*(~same[4])+.6*(~same[5])+.2*np.minimum(np.nan_to_num(dk,nan=.8)**2,6)
        geo=cdist(xq[sl],xy,'sqeuclidean')
        w0=np.exp(-np.minimum(dist/1.3,35))*(qs[sl,None]!=rs[None,:])
        # national comparable and local market variants
        f=[]
        for w in [w0,w0*np.exp(-2.5*(~same[2])-np.where(same[2],np.minimum(geo/.0015,3),0))]:
            den=w.sum(1)+1e-9;ww=w/den[:,None];mu=ww@price
            f += [b.price_log.to_numpy()[sl]-mu,np.sqrt(np.maximum(0,ww@(price**2)-mu**2)),np.log1p(den),(ww*(price[None,:]<b.price_log.to_numpy()[sl,None])).sum(1),
                ww@a.firm.to_numpy(float),ww@a.km_missing.to_numpy(float),ww@age]
        out.append(np.column_stack(f))
    return np.concatenate(out)

def matrix(tr,q):
    x,ca=raw(tr);z,cb=raw(q);m,mq=market(tr,tr),market(tr,q)
    for i in range(m.shape[1]):x['market_'+str(i)]=m[:,i];z['market_'+str(i)]=mq[:,i]
    for j in range(x.shape[1]):
        c=x.columns[j]
        x[c]=x[c].replace([np.inf,-np.inf],np.nan);z[c]=z[c].replace([np.inf,-np.inf],np.nan)
    # category codes are declared categorical if installed TabPFN signature supports it.
    enc=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)
    cats=enc.fit_transform(ca);catq=enc.transform(cb)
    X=np.c_[x.to_numpy(float),cats];V=np.c_[z.to_numpy(float),catq]
    # Keep NaNs in numerical columns; TabPFN handles missing values. CatBoost
    # uses native categoricals on the original strings.
    C=pd.concat([x,ca.add_prefix('cat_')],axis=1);D=pd.concat([z,cb.add_prefix('cat_')],axis=1)
    ci=list(range(x.shape[1],X.shape[1]))
    return X,V,C,D,ci

def constructor(cls,device,n_est,catidx):
    kw={'device':device,'n_estimators':n_est,'random_state':107}
    if 'categorical_features_indices' in inspect.signature(cls).parameters:kw['categorical_features_indices']=catidx
    return cls(**kw)
def validate(x,n):
    x=np.asarray(x,float).reshape(-1);assert len(x)==n and np.isfinite(x).all()
    return np.clip(x,0,100)
def predict(tr,q,args):
    X,V,C,D,ci=matrix(tr,q);y=tr.discount.to_numpy(float);out={}
    if args.model in ['catboost','both']:
        from catboost import CatBoostRegressor
        mod=CatBoostRegressor(loss_function='Quantile:alpha=0.5',iterations=1200,depth=6,learning_rate=.045,l2_leaf_reg=8,random_seed=107,
            verbose=False,allow_writing_files=False,thread_count=min(8,args.threads))
        mod.fit(C,y,cat_features=ci);out['catboost_median']=validate(mod.predict(D),len(V))
    if args.model in ['tabpfn','both']:
        if not args.allow_pretrained:raise RuntimeError('Verify competition rules and checkpoint license/access first, then explicitly set --allow-pretrained.')
        from tabpfn import TabPFNRegressor,TabPFNClassifier
        rg=constructor(TabPFNRegressor,args.device,args.n_estimators,ci);rg.fit(X,y)
        out['tabpfn_median']=validate(rg.predict(V,output_type='median'),len(V))
        # Hurdle architecture: independent CDF gates at exact atoms.
        probs=[]
        for cut in [0,.3]:
            lab=(y<=cut).astype(int);cl=constructor(TabPFNClassifier,args.device,args.n_estimators,ci)
            cl.fit(X,lab);probs.append(cl.predict_proba(V)[:,np.flatnonzero(cl.classes_==1)[0]])
            del cl
        zero,low=probs[0],np.maximum(probs[0],probs[1])
        tail=y>.3;reg=constructor(TabPFNRegressor,args.device,args.n_estimators,ci);reg.fit(X[tail],np.log1p(y[tail]-.3))
        qq=np.asarray(reg.predict(V,output_type='quantiles',quantiles=TAUS.tolist()),float)
        if qq.shape==(len(TAUS),len(V)):qq=qq.T
        assert qq.shape==(len(V),len(TAUS))
        qq=np.maximum.accumulate(np.maximum(.301,.3+np.expm1(qq)),axis=1)
        tau=np.clip((.5-low)/np.maximum(1-low,1e-7),TAUS[0],TAUS[-1])
        p=np.array([np.interp(tau[i],TAUS,qq[i]) for i in range(len(V))])
        p=np.where(zero>=.5,0,np.where(low>=.5,.3,p))
        out['tabpfn_hurdle']=validate(p,len(V))
        out['tabpfn_pool']=.5*(out['tabpfn_median']+out['tabpfn_hurdle'])
        if 'catboost_median' in out:out['catboost_tabpfn_pool']=.5*(out['catboost_median']+out['tabpfn_pool'])
    return out
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--group-folds',type=Path);ap.add_argument('--historical-oof',type=Path)
    ap.add_argument('--model',choices=['catboost','tabpfn','both'],default='tabpfn')
    ap.add_argument('--allow-pretrained',action='store_true');ap.add_argument('--device',default='cuda')
    ap.add_argument('--n-estimators',type=int,default=4);ap.add_argument('--threads',type=int,default=8);ap.add_argument('--pilot',action='store_true')
    args=ap.parse_args();assert hashlib.sha256(args.train.read_bytes()).hexdigest()==SHA,'unexpected train bytes'
    d=pd.read_csv(args.train,usecols=lambda c:c!='n_messages');assert len(d)==5000 and d.id.is_unique
    assert not(args.group_folds and args.historical_oof)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.historical_oof:
        hist=pd.read_csv(args.historical_oof).set_index('idx').loc[np.arange(len(d))]
        assert np.array_equal(hist.id,d.id) and np.allclose(hist.y,d.discount)
        jobs=[(f,np.flatnonzero(hist.fold!=f),np.flatnonzero(hist.fold==f)) for f in sorted(hist.fold.unique())]
    elif args.group_folds:
        jobs=[(f['fold'],np.array(f['train_idx']),np.array(f['valid_idx'])) for f in json.loads(args.group_folds.read_text())]
    else:jobs=[(f,it,iv) for f,(it,iv) in enumerate(GroupKFold(5,shuffle=True,random_state=106).split(d,groups=d.seller_id),1)]
    assert np.array_equal(np.sort(np.concatenate([j[2] for j in jobs])),np.arange(len(d)))
    config=dict(model=args.model,device=args.device,n_estimators=args.n_estimators,split='historical' if args.historical_oof else 'seller_group_106',train_sha256=SHA,allow_pretrained=args.allow_pretrained,packages={p:md.version(p) for p in ['numpy','pandas','scikit-learn']+(['tabpfn'] if args.model in ['tabpfn','both'] else [])+(['catboost'] if args.model in ['catboost','both'] else [])})
    cp=args.out/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==config,'new config needs new output path'
    else:cp.write_text(json.dumps(config,indent=2))
    for f,it,iv in jobs:
        if args.pilot and f not in [1,3]:continue
        assert not np.intersect1d(it,iv).size
        if not args.historical_oof:assert not set(d.iloc[it].seller_id)&set(d.iloc[iv].seller_id)
        path=args.out/f'fold_{f}.csv'
        if path.exists():continue
        t=time.time()
        tr,q=d.iloc[it],d.iloc[iv];P=predict(tr,q.drop(columns='discount'),args)
        res=pd.DataFrame(dict(idx=iv,id=q.id.to_numpy(),fold=f,y=q.discount.to_numpy(),**P))
        if args.historical_oof:res['P104T']=hist.iloc[iv].P103T_P104.to_numpy()
        res.to_csv(path,index=False)
        print(f,round(time.time()-t,1),{k:float(abs(q.discount.to_numpy()-v).mean()) for k,v in P.items()},flush=True)
    files=sorted(args.out.glob('fold_*.csv'));z=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert np.array_equal(z.id,d.iloc[z.idx].id) and np.allclose(z.y,d.iloc[z.idx].discount)
    assert z.idx.is_unique and np.isfinite(z.select_dtypes('number')).all().all()
    scores={c:float(abs(z.y-z[c]).mean()) for c in z if c not in ['idx','id','fold','y']}
    (args.out/'scores.json').write_text(json.dumps({'n':len(z),'n_folds':len(files),'scores':scores},indent=2))
    print(scores,'No submission.',flush=True)
if __name__=='__main__':main()
