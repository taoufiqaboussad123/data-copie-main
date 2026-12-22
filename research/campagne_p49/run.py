"""Diagnostic interne et évaluation temporelle P49."""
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
FIELDS=('month','weekday','hour','geo_time')


def time_fields(d):
    x=d[['city','seller_type','post_month','ad_weekday','ad_hour']].copy()
    x['month']=x.post_month.astype(str)
    x['weekday']=x.ad_weekday.astype(str)
    x['hour']=(x.ad_hour//4).astype(str)
    return x


def time_delta(train,query,field):
    a,b=time_fields(train),time_fields(query)
    keys=['city','seller_type']
    groups=train.discount.groupby([a[c] for c in keys])
    means=groups.mean(); medians=groups.median()
    cells=train.discount.groupby([a[c] for c in keys+[field]]).agg(['sum','count'])
    base=pd.MultiIndex.from_frame(b[keys]); cell=pd.MultiIndex.from_frame(b[keys+[field]])
    mu=means.reindex(base).fillna(train.discount.mean()).to_numpy()
    med=medians.reindex(base).fillna(train.discount.median()).to_numpy()
    stats=cells.reindex(cell).fillna(0)
    delta=.25*(stats['sum'].to_numpy()-stats['count'].to_numpy()*mu)/(stats['count'].to_numpy()+30)
    return delta,med


def geo_delta(train,query):
    delta=np.zeros(len(query)); uniform=np.zeros(len(query))
    a,b=time_fields(train),time_fields(query)
    times=['month','weekday','hour']
    for city,pos in query.groupby('city').indices.items():
        ref=train[train.city.eq(city)]
        if ref.empty: continue
        xy=ref[['lat','lon']].to_numpy(float); q=query.iloc[pos]
        uv=q[['lat','lon']].to_numpy(float); tree=cKDTree(xy)
        lists=tree.query_ball_point(uv,.04)
        rtime=a.loc[ref.index,times].to_numpy(); qtime=b.loc[q.index,times].to_numpy()
        ry=ref.discount.to_numpy(float); sellers=ref.seller_id.to_numpy()
        for j,ix in enumerate(lists):
            ix=np.asarray(ix,dtype=int)
            ix=ix[sellers[ix]!=q.seller_id.iloc[j]]
            if not len(ix): continue
            distance=np.linalg.norm(xy[ix]-uv[j],axis=1)
            ix=ix[np.lexsort((ix,distance))[:20]]
            weight=2.**(rtime[ix]==qtime[j]).sum(axis=1)
            scale=.5*len(ix)/(len(ix)+5)
            uniform[pos[j]]=ref.discount.mean()+scale*(ry[ix].mean()-ref.discount.mean())
            delta[pos[j]]=scale*(np.average(ry[ix],weights=weight)-ry[ix].mean())
        empty=uniform[pos]==0
        uniform[pos[empty]]=ref.discount.mean()
    return delta,uniform


def diagnostic(train):
    gains={k:[] for k in FIELDS}
    for it,iv in KFold(3,shuffle=True,random_state=490049).split(train):
        tr=train.iloc[it].reset_index(drop=True); q=train.iloc[iv].reset_index(drop=True)
        y=q.discount.to_numpy(float); q['discount']=np.nan
        for field in FIELDS[:3]:
            delta,base=time_delta(tr,q,field)
            gains[field].append(float((abs(y-base)-abs(y-np.clip(base+delta,0,100))).mean()))
        delta,base=geo_delta(tr,q)
        gains['geo_time'].append(float((abs(y-base)-abs(y-np.clip(base+delta,0,100))).mean()))
    return gains


def main():
    start=time.perf_counter(); path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    with np.load(ROOT/'research/campagne_p47/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id)
        fold=z['fold'].copy(); s11=z['s11'].copy()
    preds={k:s11.copy() for k in FIELDS}; diagnostics=[]
    with threadpool_limits(limits=1):
        for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
            assert np.array_equal(np.flatnonzero(fold==j),iv)
            tr=d.iloc[it].loc[lambda x:x.price_firm.eq(0)].reset_index(drop=True)
            q=d.iloc[iv].copy().reset_index(drop=True); q['discount']=np.nan
            diag=diagnostic(tr)
            eligible={k:bool(np.mean(v)>0 and sum(x>0 for x in v)>=2) for k,v in diag.items()}
            diagnostics.append(dict(fold=j,internal_gain=diag,eligible=eligible))
            for field in FIELDS:
                if not eligible[field]: continue
                delta=geo_delta(tr,q)[0] if field=='geo_time' else time_delta(tr,q,field)[0]
                use=q.price_firm.eq(0).to_numpy()
                preds[field][iv[use]]=np.clip(s11[iv[use]]+delta[use],0,100)
    y=d.discount.to_numpy(float); losses={k:abs(y-v) for k,v in preds.items()}
    losses['s11']=abs(y-s11)
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels)
    counts=np.bincount(codes,minlength=ng); rng=np.random.default_rng(490050)
    comparisons={}
    for k in FIELDS:
        gain=losses['s11']-losses[k]; sums=np.bincount(codes,weights=gain,minlength=ng)
        boot=[]
        for _ in range(100):
            ix=rng.integers(0,ng,size=(50,ng)); boot.extend(sums[ix].sum(1)/counts[ix].sum(1))
        comparisons[k]=dict(gain=float(gain.mean()),fold_gain=[float(gain[fold==j].mean()) for j in range(1,6)],
                            seller_ci95=np.quantile(boot,[.025,.975]).tolist())
    segments={c:{str(k):dict(n=len(ix),**{name:float(v[ix].mean()) for name,v in losses.items()})
                   for k,ix in d.groupby(c).indices.items()} for c in ('city','seller_type')}
    result=dict(mae={k:float(v.mean()) for k,v in losses.items()},comparisons=comparisons,
                diagnostics=diagnostics,segments=segments,seconds=time.perf_counter()-start,
                cpu_limit=CPU[1],confirmation_seeds_used=[])
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),fold=fold,s11=s11,**preds)
    print(json.dumps(result['mae']),flush=True)


if __name__=='__main__': main()
