"""Évaluation P47 sur les OOF de développement, sans entraînement."""
from research.campagne_p46.run import ROOT, CPU, adaptive

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
TRAIN_SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'


def predict(train,query,baseline):
    names=('price_age','vehicle','seller_km')
    out={name:baseline.copy() for name in names}
    for city,positions in query.groupby('city').indices.items():
        ref=train[train.city.eq(city)&train.price_firm.eq(0)]
        if ref.empty:
            continue
        q=query.iloc[positions]
        distance=np.hypot(q.lat.to_numpy()[:,None]-ref.lat.to_numpy(),
                          q.lon.to_numpy()[:,None]-ref.lon.to_numpy())
        allowed=(distance<.04)&(q.seller_id.to_numpy()[:,None]!=ref.seller_id.to_numpy())
        order=np.argsort(distance,axis=1,kind='stable')
        ranked=np.take_along_axis(allowed,order,axis=1)
        ranked &= np.cumsum(ranked,axis=1)<=20
        mask=np.zeros_like(allowed)
        np.put_along_axis(mask,order,ranked,axis=1)
        n=mask.sum(axis=1)
        norm_price=lambda x:np.log(x.price_mad.where(x.price_mad>=1000,x.price_mad*1000).to_numpy(float))
        price=np.abs(norm_price(q)[:,None]-norm_price(ref))
        age=np.abs(q.reg_year.to_numpy()[:,None]-ref.reg_year.to_numpy())
        same_make=q.make.to_numpy()[:,None]==ref.make.to_numpy()
        same_model=same_make&(q.model.to_numpy()[:,None]==ref.model.to_numpy())
        same_seller_type=q.seller_type.to_numpy()[:,None]==ref.seller_type.to_numpy()
        same_km=q.km.isna().to_numpy()[:,None]==ref.km.isna().to_numpy()
        economic=np.exp(-price/np.log(1.5)-age/5)
        weights={'price_age':economic,'vehicle':economic*(1+same_make.astype(float))*(1+3*same_model),
                 'seller_km':(1+same_seller_type.astype(float))*(1+same_km.astype(float))}
        values=ref.discount.to_numpy(float)
        use=q.price_firm.eq(0).to_numpy() & (n>0)
        for name in names:
            w=np.where(mask,weights[name],0.)
            total=w.sum(1)
            mean=np.divide(w@values,total,out=np.full(len(q),values.mean()),where=total>0)
            delta=.5*n/(n+5)*(mean-values.mean())
            out[name][positions[use]]=np.clip(baseline[positions[use]]+delta[use],0,100)
    return out


def main():
    start=time.perf_counter()
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==TRAIN_SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id)
        fold=z['fold'].copy(); s9=z['s9'].copy(); s11=z['adaptive'].copy()
    preds={k:np.empty(len(d)) for k in ('price_age','vehicle','seller_km')}
    with threadpool_limits(limits=1):
        for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
            assert np.array_equal(np.flatnonzero(fold==j),iv)
            assert not np.intersect1d(it,iv).size
            q=d.iloc[iv].copy(); q['discount']=np.nan
            reference=adaptive(d.iloc[it],q,s9[iv])
            assert np.allclose(reference,s11[iv],rtol=0,atol=1e-12)
            part=predict(d.iloc[it],q,s9[iv])
            for k,v in part.items(): preds[k][iv]=v
    preds.update(s9=s9,s11=s11)
    assert all(np.isfinite(v).all() for v in preds.values())
    y=d.discount.to_numpy(float); losses={k:abs(y-v) for k,v in preds.items()}
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels)
    counts=np.bincount(codes,minlength=ng)
    rng=np.random.default_rng(470047)
    comparisons={}
    for name in ('price_age','vehicle','seller_km'):
        comparisons[name]={}
        for ref in ('s9','s11'):
            gain=losses[ref]-losses[name]
            sums=np.bincount(codes,weights=gain,minlength=ng)
            boot=[]
            for _ in range(100):
                ix=rng.integers(0,ng,size=(50,ng))
                boot.extend(sums[ix].sum(1)/counts[ix].sum(1))
            comparisons[name][ref]=dict(gain=float(gain.mean()),
                fold_gain=[float(gain[fold==j].mean()) for j in range(1,6)],
                seller_ci95=np.quantile(boot,[.025,.975]).tolist())
    groups={'dealer':d.seller_type.eq('dealer'),'private':d.seller_type.eq('private'),
            'km_absent':d.km.isna(),'km_present':d.km.notna()}
    groups.update({f'{s}_{k}':d.seller_type.eq(s)&m for s in ('dealer','private')
                   for k,m in [('km_absent',d.km.isna()),('km_present',d.km.notna())]})
    segments={k:dict(n=int(m.sum()),**{name:float(v[m].mean()) for name,v in losses.items()})
              for k,m in groups.items()}
    result=dict(mae={k:float(v.mean()) for k,v in losses.items()},comparisons=comparisons,
                segments=segments,seed=220319,cpu_limit=CPU[1],cpu_accessible=CPU[0],
                seconds=time.perf_counter()-start,confirmation_seeds_used=[])
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),fold=fold,**preds)
    print(json.dumps(result['mae']),flush=True)


if __name__=='__main__': main()
