"""P92: spatial hurdle calibration on archived P83 T4 OOF, without P22 reconstruction.
Run: python p92_advanced_spatial_hurdle.py --root . --output research/campagne_p92
Optional --predict generates a LOCAL candidate CSV from submission12/run1.npz.
It never submits to Kaggle. Existing output folders are never overwritten.
All scores are exploratory; the two seeds reuse the same 5,000 labeled rows.
"""
from pathlib import Path
import argparse
import hashlib
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import ndtr, ndtri
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import roc_auc_score
import sklearn
import json

SHA = 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
SEEDS = (84471613, 84471614)
TAUS = np.array([.025,.075,.15,.25,.35,.5])
CUTS = np.array([0,.3,.6,1,2,3,4,5,6,8,10,12,15,18,22,28,36,45])
MAIN = 'field_distmix'


def spatial_features(train, query, pit):
    """Outer-training-only labels and ranks. No ID is a model feature.
    Same seller is excluded from kernel weights AND the city prior.
    GP fitted only on private sellers (one row per seller in official train).
    """
    y = train.discount.to_numpy(float)
    city, qcity = train.city.to_numpy(), query.city.to_numpy()
    seller, qseller = train.seller_id.to_numpy(), query.seller_id.to_numpy()
    flex = train.price_firm.eq(0).to_numpy()
    dealer = train.seller_type.eq('dealer').to_numpy()
    xy, qxy = train[['lat','lon']].to_numpy(), query[['lat','lon']].to_numpy()
    assert train.loc[~dealer,'seller_id'].is_unique, 'Private seller uniqueness failed'
    pit = np.asarray(pit, float)
    assert len(pit) == len(train) and np.isfinite(pit).all()
    props = {f'{mode}_{target}_0.015': np.zeros(len(query)) for mode in ('all','private','dealer')
             for target in ('atom','zero','tail','pit')}
    props['private_atom_gp'] = np.zeros(len(query))
    for c in np.unique(qcity):
        i = np.flatnonzero((city==c)&flex)
        j = np.flatnonzero(qcity==c)
        if not len(i):
            raise ValueError(f'No train support for city {c}')
        same = seller[i][None,:] == qseller[j,None]
        D = cdist(qxy[j],xy[i])
        D[same] = np.inf
        for mode in ('all','private','dealer'):
            mask = np.ones(len(i),bool) if mode=='all' else dealer[i]==(mode=='dealer')
            for target in ('atom','zero','tail','pit'):
                m = mask.copy()
                if target=='atom':
                    m &= y[i]>0; val = (y[i]==.3).astype(float)
                elif target=='zero':
                    val = (y[i]==0).astype(float)
                elif target=='tail':
                    m &= y[i]>.3; val = np.log(y[i]+.3)
                else:
                    val = ndtri(np.clip(pit[i],.005,.995))
                weights = np.exp(-.5*(D[:,m]/.015)**2)
                # City prior uses only other sellers as well.
                valid = (~same[:,m]).astype(float)
                prior = (valid@val[m])/np.maximum(valid.sum(1),1)
                props[f'{mode}_{target}_0.015'][j] = (weights@val[m]+3*prior)/(weights.sum(1)+3)
            if mode!='private':
                continue
            m = mask&(y[i]>0)
            if m.sum()<10:
                props['private_atom_gp'][j] = (y[i[m]]==.3).mean() if m.any() else 0
                continue
            # No private training seller can be in a held-out row in the official train.
            # In a prospective test set with private overlap, stop rather than use that seller.
            if same[:,m].any():
                raise ValueError('Private seller overlap requires refitting GP with exclusion.')
            xx = xy[i[m]]*100
            center = xx.mean(0)
            e = (y[i[m]]==.3).astype(float)
            ker = (ConstantKernel(.1,(.001,1))*Matern(1.,(.1,10),nu=1.5)
                   + WhiteKernel(.1,(.005,1)))
            gp = GaussianProcessRegressor(kernel=ker,normalize_y=False,alpha=.005,random_state=42)
            gp.fit(xx-center,e-e.mean())
            props['private_atom_gp'][j] = np.clip(gp.predict(qxy[j]*100-center)+e.mean(),0,1)
    # Explicit, stable feature ordering matches the pilot.
    order = [f'{mode}_{target}_0.015' for mode in ('all','private','dealer')
             for target in ('atom','zero','tail','pit')]
    order.insert(8,'private_atom_gp')
    return pd.DataFrame(props)[order]


def nonspatial(d):
    price=np.where(d.price_mad<1000,d.price_mad*1000,d.price_mad)
    engine=np.where(d.engine_l>10,d.engine_l/1000,d.engine_l)
    return np.column_stack([np.log(price),d.reg_year,np.log1p(d.km),engine,d.fiscal_power,
        d.seller_n_ads,d.seller_since_months,d.first_owner,d.n_photos,d.desc_length,
        d.title_length,d.phone_verified,d.post_month,d.ad_weekday,d.ad_hour,
        d.gearbox.eq('Automatic'),d.fuel.eq('Diesel'),d.service_history.eq('oui'),
        d.service_history.eq('non'),d[[c for c in d if c.startswith('opt_')]].sum(axis=1)])


def advanced_fields(train, query, pit):
    """Private-only anisotropic GP fields; residuals are inner cross-fitted."""
    select=train.seller_type.eq('private')&train.price_firm.eq(0)
    idx=np.flatnonzero(select)
    t=train.iloc[idx]
    assert t.seller_id.is_unique and not (set(t.seller_id)&set(query.seller_id))
    y=t.discount.to_numpy(float)
    x=nonspatial(t)
    yp=np.log1p(y);hat=np.zeros(len(t))
    for a,b in KFold(4,shuffle=True,random_state=92).split(t):
        m=HistGradientBoostingRegressor(loss='squared_error',max_iter=70,max_leaf_nodes=12,
            min_samples_leaf=25,learning_rate=.06,l2_regularization=10)
        m.fit(x[a],yp[a]);hat[b]=m.predict(x[b])
    res=yp-hat
    xy=t[['lat','lon']].to_numpy(); qxy=query[['lat','lon']].to_numpy()
    city=t.city.to_numpy();qcity=query.city.to_numpy()
    out=np.zeros((len(query),5))
    for c in np.unique(qcity):
        a=np.flatnonzero(city==c);b=np.flatnonzero(qcity==c)
        if len(a)<10: raise ValueError('Insufficient private spatial support in '+str(c))
        xx=xy[a]*100;center=xx.mean(0);xx-=center;vv=qxy[b]*100-center
        for k,e in enumerate([ndtri(np.clip(pit[idx[a]],.005,.995)),res[a],np.log1p(y[a]),
                (y[a]<=.3).astype(float),(y[a]==.3).astype(float)]):
            mu=np.mean(e);sd=np.std(e)
            if sd<.001:out[b,k]=mu;continue
            kernel=(ConstantKernel(.2,(.002,3))*Matern([1.,1.],(.15,10),nu=1.5)+WhiteKernel(.8,(.02,3)))
            gp=GaussianProcessRegressor(kernel=kernel,alpha=.005,normalize_y=False,random_state=23)
            gp.fit(xx,(e-mu)/sd)
            out[b,k]=gp.predict(vv)*sd+mu
    return pd.DataFrame(out,columns=['gp_private_pit','gp_private_res','gp_private_logy',
        'gp_private_low','gp_private_atom_all'])


def features(d, p, t3, s11, local, geo):
    d = d.reset_index(drop=True)
    geo = geo.reset_index(drop=True)
    gp = ndtr(geo['gp_private_pit'].to_numpy())
    raw = pd.DataFrame(dict(p=p,t3=t3,s11=s11,firm=d.price_firm,
        dealer=d.seller_type.eq('dealer').astype(int),
        km_na=d.km.isna().astype(int),age=2019-d.reg_year,
        logprice=np.log(np.where(d.price_mad<1000,d.price_mad*1000,d.price_mad)),
        photo=d.n_photos,logdesc=np.log1p(d.desc_length),
        service_yes=d.service_history.eq('oui').astype(int),
        service_no=d.service_history.eq('non').astype(int),km=np.log1p(d.km),
        local=local,gp=gp,gp_delta=gp-local))
    return (
        pd.concat([raw,geo],axis=1).to_numpy(float),
        pd.concat([raw,geo[['private_atom_gp','gp_private_pit','gp_private_res',
            'gp_private_logy','gp_private_low','gp_private_atom_all']]],axis=1).to_numpy(float)
    )


def classifier(X, target, V):
    if len(np.unique(target))==1:
        return np.repeat(float(target[0]),len(V))
    m=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=5,min_samples_leaf=35,
        learning_rate=.05,l2_regularization=8,random_state=42)
    m.fit(X,target)
    return m.predict_proba(V)[:,1]


def calibrate(X,y,p,V,pv,ordinal=True):
    """Train on held-out T4 predictions, never on the base model's fit rows."""
    m=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=90,
        max_leaf_nodes=7,min_samples_leaf=30,learning_rate=.045,
        l2_regularization=8,random_state=9111)
    m.fit(X,y-p)
    median=np.clip(pv+m.predict(V),0,100)
    p0=classifier(X,y==0,V)
    low=np.maximum(p0,classifier(X,y<=.3,V))
    atom=np.where(p0>=.5,0,np.where(low>=.5,.3,np.maximum(.3,median)))
    tail=y>.3
    qq=[]
    for tau in TAUS:
        q=HistGradientBoostingRegressor(loss='quantile',quantile=float(tau),
            max_iter=80,max_leaf_nodes=5,min_samples_leaf=25,
            learning_rate=.05,l2_regularization=8,random_state=92)
        q.fit(X[tail],y[tail]-p[tail])
        qq.append(np.maximum(.3,pv+q.predict(V)))
    qq=np.maximum.accumulate(np.array(qq).T,axis=1)
    t=np.clip((.5-low)/np.maximum(1-low,1e-5),0,.5)
    pred=np.array([np.interp(tau,TAUS,q) for tau,q in zip(t,qq)])
    dist=np.where(p0>=.5,0,np.where(low>=.5,.3,pred))
    ans={'median':median,'atom':atom,'dist':dist,'distmix':.5*dist+.5*atom}
    if ordinal:
        def expand(A,p):
            cut=np.tile(CUTS,len(A))
            return np.column_stack((np.repeat(A,len(CUTS),axis=0),cut,cut-np.repeat(p,len(CUTS))))
        lab=(np.repeat(y,len(CUTS))<=np.tile(CUTS,len(y))).astype(int)
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=80,
            learning_rate=.07,l2_regularization=12,random_state=25,
            monotonic_cst=[0]*X.shape[1]+[1,1])
        m.fit(expand(X,p),lab)
        cdf=np.maximum.accumulate(m.predict_proba(expand(V,pv))[:,1].reshape(len(V),-1),axis=1)
        pred=np.array([np.interp(.5,r,CUTS) for r in cdf])
        pred=np.where(cdf[:,0]>=.5,0,np.where(cdf[:,1]>=.5,.3,pred))
        ans.update(ordinal=pred,ordinalmix=.5*pred+.5*atom)
    return {k:np.clip(v,0,100) for k,v in ans.items()}


def advanced_calibrate(X,S,y,p,V,W,pv):
    full=calibrate(X,y,p,V,pv,ordinal=False)
    # The small model excludes the hand-engineered kernel stats, keeping
    # only the private GP atom and five private spatial fields.
    small=calibrate(S,y,p,W,pv,ordinal=False)
    return {'field':full['atom'],'field_small':small['atom'],
        'field_dist':full['dist'],'field_mix':.5*(full['atom']+small['atom']),
        'field_distmix':full['distmix']}


def bootstrap(gain,group):
    code,_=pd.factorize(group)
    n=code.max()+1
    v=np.bincount(code,weights=gain);count=np.bincount(code)
    rng=np.random.default_rng(910092);result=[]
    for _ in range(100):
        a=rng.integers(n,size=(50,n));result.extend(v[a].sum(1)/count[a].sum(1))
    return np.quantile(result,[.025,.975])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--predict',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve();out=args.output.resolve()
    path=root/'data/train.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA: raise ValueError('Wrong train SHA256')
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique
    y=d.discount.to_numpy(float);group=d.seller_id.to_numpy()
    source=root/'research/campagne_p83_quater_reprise'
    out.mkdir(parents=True,exist_ok=False)
    metrics=[];gains={};fitted=[];fold_metrics=[];spatial_auc=[]
    for seed in SEEDS:
        n=len(d);p,t3,s11,local=[np.full(n,np.nan) for _ in range(4)]
        folds=np.zeros(n,int);frames=[]
        for f in range(1,6):
            with np.load(source/f'fold_{seed}_{f}.npz',allow_pickle=False) as z:
                it,iv=z['train_idx'],z['idx']
                assert len(it)==4000 and len(iv)==1000 and not np.intersect1d(it,iv).size
                assert len(np.unique(np.r_[it,iv]))==n and (folds[iv]==0).all()
                assert np.array_equal(d.id.iloc[iv].to_numpy(str),z['id'])
                assert np.allclose(z['T4'],.5*z['S11']+.5*z['T3'],rtol=0,atol=1e-10)
                p[iv],t3[iv],s11[iv],local[iv]=z['T4'],z['T3'],z['S11'],z['local_level']
                folds[iv]=f
                frame=spatial_features(d.iloc[it],d.iloc[iv],z['pit_train'])
                advanced=advanced_fields(d.iloc[it],d.iloc[iv],z['pit_train'])
                frame=pd.concat([frame,advanced],axis=1)
                frame.index=iv;frames.append(frame)
            print(seed,f,'geo complete',flush=True)
        assert (folds>0).all() and np.isfinite([p,t3,s11,local]).all()
        geo=pd.concat(frames).sort_index()
        mask=d.seller_type.eq('private')&d.price_firm.eq(0)&d.discount.gt(0)
        spatial_auc.append({'seed':seed,'auc':roc_auc_score(y[mask]==.3,geo.loc[mask,'private_atom_gp'])})
        X,S=features(d,p,t3,s11,local,geo)
        candidates={'T4':p.copy()}
        coverage=np.zeros(n,int)
        for f in range(1,6):
            idx=np.flatnonzero(folds==f)
            for a,b in GroupKFold(5).split(idx,groups=group[idx]):
                it,iv=idx[a],idx[b]
                assert not set(group[it])&set(group[iv])
                coverage[iv]+=1
                vals=advanced_calibrate(X[it],S[it],y[it],p[it],X[iv],S[iv],p[iv])
                for k,v in vals.items():
                    candidates.setdefault(k,np.full(n,np.nan))[iv]=v
            fitted.append((X[idx],S[idx],y[idx],p[idx]))
            print(seed,f,'calibration complete',flush=True)
        assert (coverage==1).all()
        for k,v in candidates.items():
            assert np.isfinite(v).all()
            gain=np.abs(y-p)-np.abs(y-v)
            lo,hi=bootstrap(gain,group)
            gains.setdefault(k,[]).append(gain)
            metrics.append(dict(seed=seed,variant=k,mae=np.abs(y-v).mean(),gain=gain.mean(),
                lo=lo,hi=hi,wins=sum(gain[folds==f].mean()>0 for f in range(1,6))))
            for f in range(1,6):
                m=folds==f
                fold_metrics.append(dict(seed=seed,variant=k,fold=f,mae=np.abs(y[m]-v[m]).mean(),gain=gain[m].mean()))
        pd.DataFrame(dict(id=d.id,fold=folds,target=y,**candidates)).to_csv(out/f'oof_{seed}.csv',index=False)
        pd.DataFrame(metrics).to_csv(out/'results.csv',index=False)
        pd.DataFrame(fold_metrics).to_csv(out/'fold_results.csv',index=False)
    pooled=[]
    for k,vals in gains.items():
        gain=np.mean(vals,axis=0);lo,hi=bootstrap(gain,group)
        pooled.append(dict(variant=k,gain=gain.mean(),lo=lo,hi=hi))
    pd.DataFrame(pooled).to_csv(out/'pooled_same_rows.csv',index=False)
    pd.DataFrame(spatial_auc).to_csv(out/'spatial_auc.csv',index=False)
    (out/'run_info.json').write_text(json.dumps({'numpy':np.__version__,'pandas':pd.__version__,
        'sklearn':sklearn.__version__,'status':'exploratory','main':MAIN},indent=2))
    tab=pd.DataFrame(metrics);print(tab.to_string(index=False))
    if not args.predict:
        print('No test predictions or submission.');return
    main=tab[tab.variant==MAIN]
    if not ((main.gain>=.05)&(main.wins>=4)&(main.lo>0)).all():
        print('Predefined local gate not passed; no test prediction.');return
    test=pd.read_csv(root/'data/test.csv',usecols=lambda c:c!='n_messages')
    with np.load(root/'research/submission12/run1.npz',allow_pickle=False) as z:
        assert np.array_equal(test.id.to_numpy(str),z['id'])
        assert np.allclose(z['T4'],.5*z['S11']+.5*z['T3'],rtol=0,atol=1e-10)
        pv=z['T4'].copy()
        geom=pd.concat([spatial_features(d,test,z['pit_train']),advanced_fields(d,test,z['pit_train'])],axis=1)
        V,W=features(test,pv,z['T3'],z['S11'],z['local_level'],geom)
    predictions=[]
    for X,S,yy,pp in fitted:
        predictions.append(advanced_calibrate(X,S,yy,pp,V,W,pv)[MAIN])
    pred=np.mean(predictions,axis=0)
    assert len(pred)==len(test) and np.isfinite(pred).all()
    pd.DataFrame({'id':test.id,'discount':pred}).to_csv(out/'candidate_not_submitted.csv',index=False)
    print('Local candidate generated only; no Kaggle submission.')


if __name__=='__main__':
    main()
