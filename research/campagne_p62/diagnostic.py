"""P62 : diagnostic de frontières de prix, sans ajustement prédictif de remise."""
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'


def price_gap(d):
    p=d.price_mad.to_numpy(float); p=np.log(np.where(p<1000,p*1000,p))
    ref=np.full(len(d),np.median(p))
    for cols,alpha in [(['make'],30),(['make','model'],20),(['make','model','reg_year'],10)]:
        keys=list(d[cols].itertuples(index=False,name=None))
        groups=defaultdict(list)
        for j,k in enumerate(keys): groups[k].append(j)
        for ix in groups.values():
            ix=np.asarray(ix); n=len(ix)
            ref[ix]=(n*np.median(p[ix])+alpha*ref[ix])/(n+alpha)
    return p-ref


def xyz(d):
    lat=np.deg2rad(d.lat.to_numpy(float)); lon=np.deg2rad(d.lon.to_numpy(float))
    return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])


def cells(d):
    return list(zip(d.city.astype(str),np.floor(d.lat/.01).astype(int),np.floor(d.lon/.01).astype(int)))


def contrast(rows):
    groups=defaultdict(lambda:[[],[]])
    for r in rows: groups[r['stratum']][int(r['high'])].append(r['delta'])
    total=0; wsum=0; high=low=0; cities=set()
    for key,(lo,hi) in groups.items():
        if not lo or not hi: continue
        w=min(len(lo),len(hi)); total+=w*(np.mean(hi)-np.mean(lo)); wsum+=w
        low+=len(lo); high+=len(hi); cities.add(key[1])
    return dict(high=high,low=low,weight=wsum,cities=len(cities),difference=float(total/wsum) if wsum else None)


def main():
    start=time.perf_counter(); path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=['id','make','model','reg_year','price_mad','price_firm','city','lat','lon','seller_id','seller_type','discount'],dtype={'id':str,'seller_id':str})
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy()); fold=z['fold'].copy(); pred=z['adaptive'].copy()
    assert np.isfinite(d[['lat','lon','price_mad']].to_numpy()).all()
    assert (d.price_mad>0).all()
    for f,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(np.flatnonzero(fold==f),iv)
    d['resid']=d.discount.to_numpy()-pred
    d['logp']=np.log(np.where(d.price_mad<1000,d.price_mad*1000,d.price_mad))
    d['cell']=cells(d); rows=[]; edge_counts=[]
    for f in range(1,6):
        tr=d.loc[fold!=f].reset_index(drop=True); va=d.loc[fold==f].reset_index(drop=True)
        tr=tr.copy(); tr['gap']=price_gap(tr)
        stats=tr.groupby('cell').gap.agg(['size','mean'])
        effects={k:float(v['mean']*v['size']/(v['size']+10)) for k,v in stats.iterrows() if v['size']>=5}
        keys=cells(va); vectors=xyz(va)
        pairs=cKDTree(vectors).query_pairs(2*np.sin(3/(2*6371)),output_type='ndarray')
        edge_counts.append(dict(fold=f,eligible_cells=len(effects),near_pairs=len(pairs)))
        for i,j in pairs:
            a,b=va.iloc[i],va.iloc[j]; ca,cb=keys[i],keys[j]
            if a.price_firm!=0 or b.price_firm!=0 or a.seller_id==b.seller_id or ca[0]!=cb[0]: continue
            if ca not in effects or cb not in effects or ca==cb: continue
            if max(abs(ca[1]-cb[1]),abs(ca[2]-cb[2]))>1: continue
            dist=2*6371*np.arcsin(min(1,np.linalg.norm(vectors[i]-vectors[j])/2))
            pdiff=np.expm1(abs(a.logp-b.logp))
            db=int(np.searchsorted([1,2],dist,side='left')); pb=int(np.searchsorted([.1,.3],pdiff,side='left'))
            sellers=tuple(sorted((str(a.seller_type),str(b.seller_type))))
            ages=tuple(sorted((bool(a.reg_year<=2011),bool(b.reg_year<=2011))))
            rows.append(dict(stratum=(f,ca[0],db,pb,sellers,ages),high=abs(effects[ca]-effects[cb])>=.15,
                delta=float(abs(a.resid-b.resid))))
    overall=contrast(rows)
    by_fold={str(f):contrast([r for r in rows if r['stratum'][0]==f]) for f in range(1,6)}
    cities=sorted(set(r['stratum'][1] for r in rows))
    by_city={c:contrast([r for r in rows if r['stratum'][1]==c]) for c in cities}
    leave_city={c:contrast([r for r in rows if r['stratum'][1]!=c]) for c in cities}
    positive=sum(v['difference'] is not None and v['difference']>0 for v in by_fold.values())
    promising=overall['high']>=30 and overall['cities']>=3 and positive>=4
    result=dict(train_sha256=SHA,seed=220319,threshold=.15,eligible_pairs=len(rows),
        high_pairs=sum(r['high'] for r in rows),low_pairs=sum(not r['high'] for r in rows),
        matched=overall,by_fold=by_fold,by_city=by_city,leave_city_out=leave_city,
        fold_counts=edge_counts,positive_folds=positive,promising=bool(promising),
        seconds=time.perf_counter()-start,predictive_training_runs=0)
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(json.dumps({k:result[k] for k in ['eligible_pairs','high_pairs','low_pairs','matched','positive_folds','promising','seconds']}))

if __name__=='__main__': main()
