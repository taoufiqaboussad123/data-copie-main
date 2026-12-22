"""Confirmation P46, avec reprise par pli et limite CPU de P44."""
from research.campagne_p44.run import CPU, ROOT, correction
from research.submission8.prepare import predict
from research.campagne_p22 import run as p22

from pathlib import Path
import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent


def adaptive(train, query, baseline):
    result=baseline.copy()
    for city, positions in query.groupby('city').indices.items():
        ref=train[train.city.eq(city)&train.price_firm.eq(0)]
        if ref.empty:
            continue
        q=query.iloc[positions]
        d=np.hypot(q.lat.to_numpy()[:,None]-ref.lat.to_numpy(),
                   q.lon.to_numpy()[:,None]-ref.lon.to_numpy())
        allowed=(d<.04)&(q.seller_id.to_numpy()[:,None]!=ref.seller_id.to_numpy())
        order=np.argsort(d,axis=1,kind='stable')
        ranked=np.take_along_axis(allowed,order,axis=1)
        ranked &= np.cumsum(ranked,axis=1)<=20
        mask=np.zeros_like(allowed)
        np.put_along_axis(mask,order,ranked,axis=1)
        n=mask.sum(axis=1)
        values=ref.discount.to_numpy(float)
        mean=np.divide(mask@values,n,out=np.full(len(q),values.mean()),where=n>0)
        use=q.price_firm.eq(0).to_numpy() & (n>0)
        delta=.5*n/(n+5)*(mean-values.mean())
        result[positions[use]]=np.clip(baseline[positions[use]]+delta[use],0,100)
    return result


def run(seed,fold):
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    it,iv=list(KFold(5,shuffle=True,random_state=seed).split(d))[fold-1]
    assert not np.intersect1d(it,iv).size
    train=d.iloc[it].copy().reset_index(drop=True)
    query=d.iloc[iv].copy().reset_index(drop=True)
    query['discount']=np.nan
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        branches=[predict(train,query,fold,m) for m in ('A','historical','diversified')]
        s8=(branches[0]+(branches[1]+branches[2])/2)/2
        a,b,identity=p22.features(train,query,fold)
        shared,_,_=p22.distribution(a,b,train.discount.to_numpy(float),np.ones(len(train),bool),fold,1,time.perf_counter()+3600)
        s9=.75*s8+.25*shared
        p44,_=correction(train,query,s9)
        p45=adaptive(train,query,s9)
    assert identity<=1e-3 and all(np.isfinite(x).all() for x in (s9,p44,p45))
    assert np.array_equal(p45[query.price_firm.eq(1)],s9[query.price_firm.eq(1)])
    out=OUT/f'fold_{seed}_{fold}.npz'
    if out.exists(): raise FileExistsError(out)
    np.savez_compressed(out,idx=iv,id=d.id.iloc[iv].to_numpy(dtype=str),s9=s9,p44=p44,p45=p45)
    print(seed,fold,round(time.perf_counter()-start,1),'CPU',CPU,flush=True)


if __name__=='__main__':
    for seed in (460001,460002):
        for fold in range(1,6):
            if not (OUT/f'fold_{seed}_{fold}.npz').exists():
                run(seed,fold)
