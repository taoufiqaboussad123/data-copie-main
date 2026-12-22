"""P53 : bibliothèque de résidus S11 interne et correction locale."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from research.campagne_p44.run import ROOT, CPU
from research.campagne_p46.run import adaptive
from research.submission8.prepare import predict as s8_predict
from research.campagne_p22 import run as p22
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
SEED=220319


def load():
    p=ROOT/'data/train.csv'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(p,usecols=lambda c:c!='n_messages')
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        f,s9,s11=z['fold'].copy(),z['s9'].copy(),z['adaptive'].copy()
    splits=list(KFold(5,shuffle=True,random_state=SEED).split(d))
    for j,(_,v) in enumerate(splits,1): assert np.array_equal(np.flatnonzero(f==j),v)
    return d,f,s9,s11,splits


def s11_predict(tr,q,fold):
    q=q.copy(); q['discount']=np.nan
    branches=[s8_predict(tr,q,fold,m) for m in ('A','historical','diversified')]
    s8=(branches[0]+(branches[1]+branches[2])/2)/2
    a,b,identity=p22.features(tr,q,fold)
    shared,_,_=p22.distribution(a,b,tr.discount.to_numpy(float),np.ones(len(tr),bool),
                                 fold,1,time.perf_counter()+850)
    assert identity<=1e-3
    return adaptive(tr,q,.75*s8+.25*shared)


def correction(ref,q,base):
    local=base.copy(); city_control=base.copy(); counts=np.zeros(len(q),int)
    residual=ref.residual.to_numpy(float)
    for city,positions in q.groupby('city').indices.items():
        ix=np.flatnonzero(ref.city.eq(city).to_numpy())
        if not len(ix): continue
        r=ref.iloc[ix]; x=q.iloc[positions]
        dist=np.hypot(x.lat.to_numpy()[:,None]-r.lat.to_numpy(),x.lon.to_numpy()[:,None]-r.lon.to_numpy())
        valid=(dist<.04)&(x.seller_id.to_numpy()[:,None]!=r.seller_id.to_numpy())
        order=np.argsort(dist,axis=1,kind='stable')
        ranked=np.take_along_axis(valid,order,axis=1)
        ranked &= np.cumsum(ranked,axis=1)<=20
        mask=np.zeros_like(valid); np.put_along_axis(mask,order,ranked,axis=1)
        n=mask.sum(1); counts[positions]=n
        for k in np.flatnonzero(x.price_firm.eq(0).to_numpy() & (n>0)):
            pos=positions[k]; scale=.5*n[k]/(n[k]+5)
            local[pos]=np.clip(base[pos]+scale*np.median(residual[ix[mask[k]]]),0,100)
            city_control[pos]=np.clip(base[pos]+scale*np.median(residual[ix]),0,100)
    return local,city_control,counts


def fold_run(j):
    out=OUT/f'fold_{j}.npz'
    if out.exists(): raise FileExistsError(out)
    d,f,s9,s11,splits=load(); it,iv=splits[j-1]
    ia,ib=next(KFold(4,shuffle=True,random_state=530053+j).split(it))
    fit,cal=it[ia],it[ib]
    assert not np.intersect1d(fit,cal).size and not np.intersect1d(it,iv).size
    tr=d.iloc[fit].copy().reset_index(drop=True)
    cq=d.iloc[cal].copy().reset_index(drop=True); cq['discount']=np.nan
    q=d.iloc[iv].copy().reset_index(drop=True); q['discount']=np.nan
    with threadpool_limits(limits=1):
        # Les références géographiques internes sont elles aussi limitées à fit.
        cp=s11_predict(tr,cq,j)
        ref=d.iloc[cal].copy().reset_index(drop=True)
        ref=ref[ref.price_firm.eq(0)].reset_index(drop=True)
        ref['residual']=(d.discount.to_numpy(float)[cal]-cp)[d.price_firm.to_numpy()[cal]==0]
        # Parité de la correction historique sur le pli externe, sans sa cible.
        rebuilt=adaptive(d.iloc[it].reset_index(drop=True),q,s9[iv])
        parity=float(abs(rebuilt-s11[iv]).max()); assert parity<1e-10
        local,city,n=correction(ref,q,s11[iv])
    assert np.isfinite(local).all() and np.array_equal(local[q.price_firm.eq(1)],s11[iv][q.price_firm.eq(1)])
    np.savez_compressed(out,idx=iv,fit=fit,cal=cal,cal_pred=cp,s11=s11[iv],local=local,city=city,
                        neighbors=n,parity=parity)
    print('pli',j,'sauvé',flush=True)


def summarize():
    d,f,_,s11,_=load(); y=d.discount.to_numpy(float)
    pred={k:np.full(len(d),np.nan) for k in ('local','city')}; n=np.zeros(len(d),int)
    completed=[]
    for j in range(1,6):
        p=OUT/f'fold_{j}.npz'
        if not p.exists(): continue
        with np.load(p,allow_pickle=False) as z:
            ix=z['idx']; assert np.array_equal(ix,np.flatnonzero(f==j))
            for k in pred: pred[k][ix]=z[k]
            n[ix]=z['neighbors']; completed.append(j)
    if not completed: return
    valid=np.isin(f,completed); pred['s11']=s11
    losses={k:abs(y-v) for k,v in pred.items()}
    groups={'all':valid,'old_flexible_km_missing':valid & d.reg_year.le(2011).to_numpy() & d.price_firm.eq(0).to_numpy() & d.km.isna().to_numpy(),
            'dealer':valid & d.seller_type.eq('dealer').to_numpy(),'private':valid & d.seller_type.eq('private').to_numpy(),
            'km_missing':valid & d.km.isna().to_numpy()}
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels)
    rng=np.random.default_rng(530053); result={'completed_folds':completed,'seed':SEED,'segments':{},'confirmation_seeds_used':[]}
    for label,m in groups.items():
        if not m.any(): continue
        counts=np.bincount(codes[m],minlength=ng)
        rec={'n':int(m.sum()),'mae':{k:float(v[m].mean()) for k,v in losses.items()},
             'coverage':float((n[m]>0).mean()),'comparisons':{}}
        for k in ('local','city'):
            gain=losses['s11'][m]-losses[k][m]; sums=np.bincount(codes[m],weights=gain,minlength=ng)
            draws=[]
            for _ in range(100):
                ix=rng.integers(0,ng,size=(50,ng)); den=counts[ix].sum(1)
                draws.extend(sums[ix].sum(1)[den>0]/den[den>0])
            delta=losses['s11']-losses[k]
            rec['comparisons'][k]={'gain':float(gain.mean()),'fold_gain':{str(j):float(delta[m & (f==j)].mean()) for j in completed if (m & (f==j)).any()},
                                   'seller_ci95':np.quantile(draws,[.025,.975]).tolist()}
        result['segments'][label]=rec
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),fold=f,s11=s11,local=pred['local'],city=pred['city'],neighbors=n,valid=valid)


def main():
    if len(sys.argv)>1:
        fold_run(int(sys.argv[1])); return
    start=time.perf_counter(); deadline=start+900
    for j in range(1,6):
        if (OUT/f'fold_{j}.npz').exists(): continue
        remaining=deadline-time.perf_counter()
        if remaining<=0: break
        try:
            subprocess.run([sys.executable,'-B','-m','research.campagne_p53.run',str(j)],check=True,timeout=remaining)
        except subprocess.TimeoutExpired:
            print('Budget atteint au pli',j,flush=True); break
    summarize()
    print('Durée',round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__': main()
