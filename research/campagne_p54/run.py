"""P54 : distribution empirique spatiale régularisée, sans ajustement de modèle."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
LEVELS=np.array([.1,.25,.5,.75,.9])


def quantile(values, levels):
    a=np.sort(values)
    return a[np.clip(np.ceil(np.asarray(levels)*len(a)).astype(int)-1,0,len(a)-1)]


def mixture(city, neighbors, levels):
    v=np.r_[city,neighbors]
    w=np.r_[np.full(len(city),5/len(city)),np.ones(len(neighbors))]
    order=np.argsort(v,kind='stable'); v=v[order]; w=w[order]
    c=np.cumsum(w)/(len(neighbors)+5)
    return v[np.minimum(np.searchsorted(c,levels,side='left'),len(v)-1)]


def events(a):
    return np.array([(a==0).mean(),(a<=.3).mean(),(a>=15).mean()])


def fold_run(d,it,iv,s9,s11):
    tr=d.iloc[it]; q=d.iloc[iv].copy(); q['discount']=np.nan
    nrow=len(q); pred=s11[iv].copy(); parity=s9[iv].copy(); counts=np.zeros(nrow,int)
    pc=np.full((nrow,3),np.nan); pl=pc.copy()
    qc=np.full((nrow,len(LEVELS)),np.nan); ql=qc.copy()
    for city,positions in q.groupby('city').indices.items():
        ref=tr[tr.city.eq(city)&tr.price_firm.eq(0)]
        if ref.empty: continue
        for pos in positions:
            row=q.iloc[pos]
            dist=np.hypot(ref.lat.to_numpy()-row.lat,ref.lon.to_numpy()-row.lon)
            allowed=ref.seller_id.to_numpy()!=row.seller_id
            idx=np.flatnonzero(allowed & (dist<.04))
            idx=idx[np.argsort(dist[idx],kind='stable')[:20]]
            n=len(idx); counts[pos]=n
            if n and row.price_firm==0:
                raw=ref.discount.to_numpy(float)
                parity[pos]=np.clip(s9[iv[pos]]+.5*n/(n+5)*(raw[idx].mean()-raw.mean()),0,100)
            if row.price_firm!=0: continue
            city_values=ref.discount.to_numpy(float)[allowed]
            if not len(city_values): continue
            pc[pos]=events(city_values); qc[pos]=quantile(city_values,LEVELS)
            if not n:
                pl[pos]=pc[pos]; ql[pos]=qc[pos]; continue
            local=ref.discount.to_numpy(float)[idx]
            pl[pos]=(5*pc[pos]+n*events(local))/(n+5)
            ql[pos]=mixture(city_values,local,LEVELS)
            b=s11[iv[pos]]
            u=((city_values<b).mean()+(city_values<=b).mean())/2
            shift=mixture(city_values,local,[u])[0]-quantile(city_values,[u])[0]
            pred[pos]=np.clip(b+.5*shift,0,100)
    err=float(abs(parity-s11[iv]).max())
    assert err<1e-10 and np.isfinite(pred).all()
    assert np.array_equal(pred[q.price_firm.eq(1).to_numpy()],s11[iv][q.price_firm.eq(1).to_numpy()])
    return pred,counts,pc,pl,qc,ql,err


def main():
    start=time.perf_counter(); deadline=start+600
    path=ROOT/'data/train.csv'; assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        f,s9,s11=z['fold'].copy(),z['s9'].copy(),z['adaptive'].copy()
    pred=np.empty(len(d)); n=np.zeros(len(d),int); parity=[]
    pc=np.full((len(d),3),np.nan); pl=pc.copy()
    qc=np.full((len(d),len(LEVELS)),np.nan); ql=qc.copy()
    with threadpool_limits(limits=1):
        for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
            assert np.array_equal(iv,np.flatnonzero(f==j)) and not np.intersect1d(it,iv).size
            if time.perf_counter()>deadline: raise TimeoutError('Budget P54')
            p,c,a,b,e,g,err=fold_run(d,it,iv,s9,s11)
            pred[iv]=p; n[iv]=c; pc[iv]=a; pl[iv]=b; qc[iv]=e; ql[iv]=g; parity.append(err)
            print('pli',j,'secondes',round(time.perf_counter()-start,1),flush=True)
    y=d.discount.to_numpy(float); flex=d.price_firm.eq(0).to_numpy()
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels)
    rng=np.random.default_rng(540054)
    groups={'all':np.ones(len(d),bool),'negotiable':flex,'old_flexible_km_missing':flex&d.reg_year.le(2011).to_numpy()&d.km.isna().to_numpy(),
            'dealer':d.seller_type.eq('dealer').to_numpy(),'private':d.seller_type.eq('private').to_numpy(),
            'km_missing':d.km.isna().to_numpy()}
    result={'seed':220319,'parity_max':max(parity),'confirmation_seeds_used':[],'segments':{}}
    for label,m in groups.items():
        gain=abs(y[m]-s11[m])-abs(y[m]-pred[m])
        sums=np.bincount(codes[m],weights=gain,minlength=ng); counts=np.bincount(codes[m],minlength=ng)
        draws=[]
        for _ in range(100):
            ix=rng.integers(0,ng,size=(50,ng)); den=counts[ix].sum(1)
            draws.extend(sums[ix].sum(1)[den>0]/den[den>0])
        result['segments'][label]=dict(n=int(m.sum()),s11_mae=float(abs(y[m]-s11[m]).mean()),
            p54_mae=float(abs(y[m]-pred[m]).mean()),gain=float(gain.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),
            fold_gain=[float((abs(y-s11)-abs(y-pred))[m&(f==j)].mean()) for j in range(1,6)],
            with_neighbors=int((m&flex&(n>0)).sum()))
    valid=flex & np.isfinite(pc).all(1) & np.isfinite(pl).all(1)
    target=np.column_stack([y==0,y<=.3,y>=15]).astype(float)
    def pinball(q):
        e=y[valid,None]-q[valid]; return np.maximum(LEVELS*e,(LEVELS-1)*e).mean(0).tolist()
    result['distribution']={'n':int(valid.sum()),'events':['zero','at_most_0.3','at_least_15'],
        'observed_rate':target[valid].mean(0).tolist(),'city_mean_probability':pc[valid].mean(0).tolist(),
        'local_mean_probability':pl[valid].mean(0).tolist(),
        'city_brier':((pc[valid]-target[valid])**2).mean(0).tolist(),
        'local_brier':((pl[valid]-target[valid])**2).mean(0).tolist(),
        'quantile_levels':LEVELS.tolist(),'city_pinball':pinball(qc),'local_pinball':pinball(ql),
        'local_strict_coverage':(y[valid,None]<ql[valid]).mean(0).tolist(),
        'local_inclusive_coverage':(y[valid,None]<=ql[valid]).mean(0).tolist()}
    result['seconds']=time.perf_counter()-start
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),fold=f,s11=s11,p54=pred,neighbors=n,
                        p_city=pc,p_local=pl,q_city=qc,q_local=ql,levels=LEVELS)
    print('Terminé',round(result['seconds'],1),'s',flush=True)


if __name__=='__main__': main()
