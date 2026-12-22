"""Comparaisons géographiques sur les seuls plis de développement."""
from research.campagne_p44.run import CPU, ROOT

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent


def haversine(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    dlat = b-a
    dlon = np.radians(lon2-lon1)
    h = np.sin(dlat/2)**2 + np.cos(a)*np.cos(b)*np.sin(dlon/2)**2
    return 6371.0088*2*np.arcsin(np.sqrt(np.clip(h,0,1)))


def predict(train, query, baseline, combined=False):
    names = ['p44','km','weighted','adaptive'] + (['combined'] if combined else [])
    out = {name:baseline.copy() for name in names}
    for city, positions in query.groupby('city').indices.items():
        ref = train[train.city.eq(city) & train.price_firm.eq(0)]
        if ref.empty:
            continue
        q = query.iloc[positions]
        degree = np.hypot(q.lat.to_numpy()[:,None]-ref.lat.to_numpy(),
                          q.lon.to_numpy()[:,None]-ref.lon.to_numpy())
        km = haversine(q.lat.to_numpy()[:,None],q.lon.to_numpy()[:,None],
                       ref.lat.to_numpy(),ref.lon.to_numpy())
        allowed = q.seller_id.to_numpy()[:,None] != ref.seller_id.to_numpy()
        values = ref.discount.to_numpy(float)
        city_mean = values.mean()
        masks = {'p44':allowed & (degree<.02), 'km':allowed & (km<2),
                 'weighted':allowed & (degree<.02), 'adaptive':allowed & (degree<.04)}
        if combined:
            masks['combined'] = allowed & (km<4)
        for name in names:
            mask = masks[name].copy()
            distance = km if name=='combined' else degree
            if name in ('adaptive','combined'):
                order = np.argsort(distance,axis=1,kind='stable')
                ranked = np.take_along_axis(mask,order,axis=1)
                ranked &= np.cumsum(ranked,axis=1)<=20
                mask = np.zeros_like(mask)
                np.put_along_axis(mask,order,ranked,axis=1)
            n = mask.sum(axis=1)
            w = mask.astype(float)
            if name=='weighted':
                w *= np.exp(-degree/.02)
            elif name=='combined':
                w *= np.exp(-km/2)
            total = w.sum(axis=1)
            mean = np.divide(w@values,total,out=np.full(len(q),city_mean),where=total>0)
            use = q.price_firm.eq(0).to_numpy() & (n>0)
            delta = .5*n/(n+5)*(mean-city_mean)
            out[name][positions[use]] = np.clip(baseline[positions[use]]+delta[use],0,100)
    return out


def main():
    start = time.perf_counter()
    path = ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d = pd.read_csv(path,usecols=lambda c:c!='n_messages')
    with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id) and np.array_equal(z['idx'],np.arange(len(d)))
        baseline, fold = z['s9'].copy(), z['fold'].copy()
    splits = list(KFold(5,shuffle=True,random_state=220319).split(d))
    for j,(_,iv) in enumerate(splits,1):
        assert np.array_equal(np.flatnonzero(fold==j),iv)
    y=d.discount.to_numpy(float)

    def evaluate(combined):
        names = ['p44','km','weighted','adaptive'] + (['combined'] if combined else [])
        predictions = {name:np.empty(len(d)) for name in names}
        for it,iv in splits:
            query=d.iloc[iv].copy(); query['discount']=np.nan
            part=predict(d.iloc[it],query,baseline[iv],combined)
            for name in names:
                predictions[name][iv]=part[name]
        return predictions

    with threadpool_limits(limits=1):
        pred=evaluate(False)
        loss={name:abs(y-p) for name,p in pred.items()}
        eligible={name:bool((loss['p44']-loss[name]).mean()>0 and
            sum((loss['p44']-loss[name])[fold==j].mean()>0 for j in range(1,6))>=4)
            for name in ('km','weighted','adaptive')}
        if all(eligible.values()):
            pred=evaluate(True)
    pred['s9']=baseline
    loss={name:abs(y-p) for name,p in pred.items()}
    assert abs(loss['p44'].mean()-3.00554)<.00001
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels)
    counts=np.bincount(codes,minlength=ng)
    rng=np.random.default_rng(450045)
    comparisons={}
    for name in pred:
        comparisons[name]={}
        for ref in ('s9','p44'):
            gain=loss[ref]-loss[name]
            sums=np.bincount(codes,weights=gain,minlength=ng)
            draws=[]
            for _ in range(100):
                ix=rng.integers(0,ng,size=(50,ng))
                draws.extend(sums[ix].sum(1)/counts[ix].sum(1))
            comparisons[name][ref]=dict(gain=float(gain.mean()),
                fold_gain=[float(gain[fold==j].mean()) for j in range(1,6)],
                seller_ci95=np.quantile(draws,[.025,.975]).tolist())
    segments={}
    for col in ('city','seller_type','price_firm'):
        segments[col]={str(k):dict(n=len(ix),**{name:float(v[ix].mean()) for name,v in loss.items()})
                       for k,ix in d.groupby(col).indices.items()}
    result=dict(mae={k:float(v.mean()) for k,v in loss.items()},comparisons=comparisons,
                combination_eligible=eligible,segments=segments,cpu_accessible=CPU[0],cpu_limit=CPU[1],
                seconds=time.perf_counter()-start,seed=220319,reserved_seeds_used=[])
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),fold=fold,**pred)
    print(json.dumps(result['mae']),eligible,flush=True)


if __name__=='__main__':
    main()
