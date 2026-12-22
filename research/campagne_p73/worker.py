"""Une reconstruction imbriquée de S11 et des corrections figées."""
from research.campagne_p44.run import CPU, ROOT
from research.campagne_p46.run import adaptive
from research.submission8.prepare import predict
from research.campagne_p22 import run as p22
from research.campagne_p54.run import mixture, quantile
from pathlib import Path
import hashlib
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
SHA = "a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"

def corrections(train, query, s11):
    radial, targeted = s11.copy(), s11.copy()
    for city, positions in query.groupby("city").indices.items():
        ref = train[train.city.eq(city) & train.price_firm.eq(0)]
        if ref.empty:
            continue
        q = query.iloc[positions]
        xy = ref[["lat","lon"]].to_numpy(float)
        uv = q[["lat","lon"]].to_numpy(float)
        sellers = ref.seller_id.to_numpy()
        allowed = q.seller_id.to_numpy()[:,None] != sellers[None,:]
        dist = np.hypot(uv[:,None,0]-xy[None,:,0], uv[:,None,1]-xy[None,:,1])
        n = np.minimum(20, (allowed & (dist < .04)).sum(axis=1))
        center = np.median(xy,axis=0)
        r = np.linalg.norm(xy-center,axis=1)
        rq = np.linalg.norm(uv-center,axis=1)
        edges = np.unique(np.quantile(r,[.25,.5,.75]))
        tb, qb = np.searchsorted(edges,r,side="right"), np.searchsorted(edges,rq,side="right")
        values = ref.discount.to_numpy(float)
        city_mean = values.mean()
        means = np.array([(values[tb==b].sum()+20*city_mean)/((tb==b).sum()+20)
                          for b in range(len(edges)+1)])
        use = q.price_firm.eq(0).to_numpy()
        delta = .25*5/(n+5)*(means[qb]-city_mean)
        radial[positions[use]] = np.clip(s11[positions[use]]+delta[use],0,100)
        target = use & q.reg_year.le(2011).to_numpy() & q.km.isna().to_numpy()
        for k in np.flatnonzero(target):
            idx = np.flatnonzero(allowed[k] & (dist[k]<.04))
            idx = idx[np.argsort(dist[k,idx],kind="stable")[:20]]
            if not len(idx):
                continue
            cv = values[allowed[k]]
            if not len(cv):
                continue
            b = s11[positions[k]]
            u = ((cv<b).mean()+(cv<=b).mean())/2
            shift = mixture(cv,values[idx],[u])[0]-quantile(cv,[u])[0]
            targeted[positions[k]] = np.clip(b+.5*shift,0,100)
    return targeted, radial

def main():
    seed, fold = map(int,sys.argv[1:])
    assert seed in (730001,730002) and 1<=fold<=5
    path=ROOT/"data/train.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!="n_messages")
    assert len(d)==5000 and d.id.is_unique
    it,iv=list(KFold(5,shuffle=True,random_state=seed).split(d))[fold-1]
    assert not np.intersect1d(it,iv).size
    train=d.iloc[it].copy().reset_index(drop=True)
    query=d.iloc[iv].copy().reset_index(drop=True)
    query["discount"]=np.nan
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        branches=[predict(train,query,fold,m) for m in ("A","historical","diversified")]
        s8=(branches[0]+(branches[1]+branches[2])/2)/2
        a,b,identity=p22.features(train,query,fold)
        shared,_,_=p22.distribution(a,b,train.discount.to_numpy(float),
            np.ones(len(train),bool),fold,1,time.perf_counter()+2400)
        s9=.75*s8+.25*shared
        s11=adaptive(train,query,s9)
        p55,p48=corrections(train,query,s11)
        both=np.clip(s11+(p55-s11)+(p48-s11),0,100)
    assert identity<=1e-3
    pred=np.column_stack([s11,p55,p48,both])
    assert np.isfinite(pred).all() and ((pred>=0)&(pred<=100)).all()
    out=OUT/f"fold_{seed}_{fold}.npz"
    if out.exists(): raise FileExistsError(out)
    tmp=OUT/f"fold_{seed}_{fold}.tmp"
    with tmp.open("wb") as f:
        np.savez_compressed(f,idx=iv,id=d.id.iloc[iv].to_numpy(dtype=str),pred=pred)
    tmp.replace(out)
    print(seed,fold,"seconds",round(time.perf_counter()-start,2),"CPU",CPU,flush=True)

if __name__=="__main__": main()
