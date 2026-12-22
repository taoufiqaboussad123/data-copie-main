"""P48 : corrections spatiales calculées dans le train de chaque pli."""
from research.campagne_p44.run import ROOT, CPU
from research.campagne_p46.run import adaptive

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent


def spatial(train,query,s11):
    outputs={k:s11.copy() for k in ('radial','density')}
    profiles=[]
    for city,positions in query.groupby('city').indices.items():
        ref=train[train.city.eq(city)&train.price_firm.eq(0)]
        if ref.empty:
            continue
        q=query.iloc[positions]
        xy=ref[['lat','lon']].to_numpy(float)
        uv=q[['lat','lon']].to_numpy(float)
        center=np.median(xy,axis=0)
        r=np.linalg.norm(xy-center,axis=1)
        rq=np.linalg.norm(uv-center,axis=1)
        radial_edges=np.unique(np.quantile(r,[.25,.5,.75]))
        tree=cKDTree(xy)
        sellers=ref.seller_id.to_numpy(); qs=q.seller_id.to_numpy()
        def density(coords,ids):
            lists=tree.query_ball_point(coords,r=.02)
            return np.array([sum(sellers[i]!=sid for i in ix) for ix,sid in zip(lists,ids)])
        dt=density(xy,sellers); dq=density(uv,qs)
        density_edges=np.unique(np.quantile(dt,[.25,.5,.75]))
        n=np.array([min(20,sum(sellers[i]!=sid for i in ix))
                    for ix,sid in zip(tree.query_ball_point(uv,r=.04),qs)])
        values=ref.discount.to_numpy(float); city_mean=values.mean()
        for name,edges,train_value,query_value in (
                ('radial',radial_edges,r,rq),('density',density_edges,dt,dq)):
            tb=np.searchsorted(edges,train_value,side='right')
            qb=np.searchsorted(edges,query_value,side='right')
            means=np.array([(values[tb==b].sum()+20*city_mean)/((tb==b).sum()+20)
                            for b in range(len(edges)+1)])
            delta=.25*5/(n+5)*(means[qb]-city_mean)
            use=q.price_firm.eq(0).to_numpy()
            outputs[name][positions[use]]=np.clip(s11[positions[use]]+delta[use],0,100)
            profiles.append(dict(city=city,kind=name,edges=edges.tolist(),
                                 counts=np.bincount(tb,minlength=len(edges)+1).tolist(),
                                 means=means.tolist()))
    return outputs,profiles


def main():
    start=time.perf_counter()
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    with np.load(ROOT/'research/campagne_p47/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id)
        fold=z['fold'].copy(); s9=z['s9'].copy(); s11=z['s11'].copy()
    preds={k:np.empty(len(d)) for k in ('radial','density')}; profiles=[]
    with threadpool_limits(limits=1):
        for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
            assert np.array_equal(np.flatnonzero(fold==j),iv) and not np.intersect1d(it,iv).size
            q=d.iloc[iv].copy(); q['discount']=np.nan
            reference=adaptive(d.iloc[it],q,s9[iv])
            assert np.allclose(reference,s11[iv],rtol=0,atol=1e-12)
            part,prof=spatial(d.iloc[it],q,reference)
            for k,v in part.items(): preds[k][iv]=v
            profiles.extend(dict(fold=j,**p) for p in prof)
    preds.update(s9=s9,s11=s11)
    y=d.discount.to_numpy(float); losses={k:abs(y-v) for k,v in preds.items()}
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels)
    counts=np.bincount(codes,minlength=ng); rng=np.random.default_rng(480048)
    comparisons={}
    for name in ('radial','density'):
        comparisons[name]={}
        for ref in ('s11','s9'):
            gain=losses[ref]-losses[name]
            sums=np.bincount(codes,weights=gain,minlength=ng)
            draws=[]
            for _ in range(100):
                ix=rng.integers(0,ng,size=(50,ng))
                draws.extend(sums[ix].sum(1)/counts[ix].sum(1))
            comparisons[name][ref]=dict(gain=float(gain.mean()),
                fold_gain=[float(gain[fold==j].mean()) for j in range(1,6)],
                seller_ci95=np.quantile(draws,[.025,.975]).tolist())
    segments={city:dict(n=len(ix),**{k:float(v[ix].mean()) for k,v in losses.items()})
              for city,ix in d.groupby('city').indices.items()}
    result=dict(mae={k:float(v.mean()) for k,v in losses.items()},comparisons=comparisons,
                cities=segments,seconds=time.perf_counter()-start,cpu_limit=CPU[1],
                cpu_accessible=CPU[0],confirmation_seeds_used=[])
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    (OUT/'profiles.json').write_text(json.dumps(profiles,indent=2,ensure_ascii=False),encoding='utf8')
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),fold=fold,**preds)
    print(json.dumps(result['mae']),flush=True)


if __name__=='__main__': main()
