"""P0/P1. Exécution depuis la racine avec python -B -m research.campagne_01.validation."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import json, sys, time, hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import KFold, GroupKFold
from kit.research_missingness_local_20261213 import (prep_dense, strict_gap_features,
    price_gap_fold, hgb_fit, HGB_PARAMS, RESIDUAL_PARAMS, splits_for)
from kit.data import DATA, ROOT
D=Path(__file__).resolve().parent
T=pd.read_csv(DATA/'train.csv')
Y=T.discount.to_numpy(float)
protocols={'42':(42,False),'2025':(2025,False),'seller':(2026,True),'hybride':(613,False)}
gap='market_log_price_gap_oof'
cols=[gap,'vehicle_age','log_km','price_mad','reg_year','km']
clock=time.perf_counter

def hybrid(t,seed):
    rng=np.random.default_rng(seed)
    folds=np.full(len(t),-1)
    # Répartir chaque professionnel récurrent sur autant de plis que possible.
    sizes=np.zeros(5,int)
    for _,idx in t.groupby('seller_id',sort=True).indices.items():
        if len(idx)<2: continue
        order=np.argsort(sizes+rng.random(5))
        assign=np.resize(order,len(idx))
        folds[rng.permutation(idx)]=assign
        sizes+=np.bincount(assign,minlength=5)
    for typ in ('dealer','private'):
        ix=np.flatnonzero((folds<0)&t.seller_type.eq(typ).to_numpy())
        folds[rng.permutation(ix)]=np.resize(np.argsort(sizes),len(ix))
        sizes+=np.bincount(folds[ix],minlength=5)
    assert (folds>=0).all()
    return [(np.where(folds!=j)[0],np.where(folds==j)[0]) for j in range(5)]

def partitions(name):
    seed,grp=protocols[name]
    return hybrid(T,seed) if name=='hybride' else splits_for(T,seed,grp)

def normalized(t,mode):
    z=t.copy()
    if mode in ('prix','deux'):
        z['price_mad']=t.price_mad.where(t.price_mad>=1000,t.price_mad*1000)
    if mode in ('moteur','deux'):
        z['engine_l']=t.engine_l.where(t.engine_l<=10,t.engine_l/1000)
    return z

def features(tr,va,mode,seed,grp,inside):
    z,w=normalized(tr,mode),normalized(va,mode)
    if inside:
        x,b=strict_gap_features(z,w,seed,grp,3)
    else:
        x,b,_,_=price_gap_fold(z,w,seed,grp)
    for a,raw in [(x,tr),(b,va)]:
        for col,flag in [('price_mad','prix'),('engine_l','moteur')]:
            if mode in (flag,'deux'):
                a[col+'_original']=raw[col].to_numpy()
                a[col+'_format']=(a[col]!=a[col+'_original']).astype(int)
    return x,b

def correction(x,b,y,base,seed):
    m=HGB(**RESIDUAL_PARAMS,random_state=seed).fit(x,y-x.base_oof_prediction.to_numpy())
    out=base.copy()
    mask=b.price_firm.eq(0)
    q=b[cols].copy()
    q['base_oof_prediction']=base
    out[mask]=np.maximum(0,base[mask]+m.predict(q.loc[mask]))
    return out

def run(p,fold,i,v,mode):
    seed,grp=protocols[p]
    tr,va=T.iloc[i],T.iloc[v]
    t0=clock()
    xf,xv=features(tr,va,mode,seed+100*fold,grp,False)
    aux=np.expm1(np.log1p(xv.price_mad.to_numpy())-xv[gap].to_numpy())
    a,b=prep_dense(xf,xv)
    base=hgb_fit(a,b,xf,va,Y[i],seed+fold,'percentage')
    shared=clock()-t0
    r={'idx':v,'aux':aux,'base':base,'shared':shared}
    ix=np.flatnonzero(tr.price_firm.to_numpy()==0)
    inner=list(GroupKFold(3).split(ix,groups=tr.iloc[ix].seller_id) if grp else
               KFold(3,shuffle=True,random_state=seed+707+fold).split(ix))
    for old in ([True,False] if mode=='brut' else [False]):
        start=clock()
        parts=[]
        for j,(ia,ib) in enumerate(inner):
            tri,hoi=ix[ia],ix[ib]
            if old:
                ai,bi,hold=a[tri],a[hoi],xf.iloc[hoi]
            else:
                fit,hold=features(tr.iloc[tri],tr.iloc[hoi],mode,seed+fold*10000+j,grp,True)
                ai,bi=prep_dense(fit,hold)
            m=HGB(**dict(HGB_PARAMS,random_state=seed+fold*1000+j)).fit(ai,Y[i[tri]])
            h=hold[cols].copy()
            h['base_oof_prediction']=np.maximum(0,m.predict(bi))
            h.index=hoi
            parts.append(h)
        meta=pd.concat(parts).sort_index()
        assert np.array_equal(meta.index,ix)
        key='historique' if old else 'strict'
        r[key]=correction(meta,xv,Y[i[ix]],base,seed+fold)
        r[key+'_sec']=clock()-start+shared
    return r

def save(path,**values):
    assert not path.exists()
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f: np.savez_compressed(f,**values)
    tmp.rename(path)

def main():
    mode=sys.argv[1]
    for p in sys.argv[2:]:
        for fold,(i,v) in enumerate(partitions(p),1):
            path=D/f'{mode}_{p}_{fold}.npz'
            if path.exists(): continue
            start=clock()
            r=run(p,fold,i,v,mode)
            r['elapsed']=clock()-start
            save(path,**r)
            print(mode,p,fold,round(r['elapsed'],2),{k:round(np.abs(Y[v]-r[k]).mean(),6) for k in ['base','historique','strict'] if k in r},flush=True)
        if mode=='brut' and p!='hybride':
            a=json.loads((ROOT/'models/missingness_local_results_20261213.json').read_text())['protocol_results'][list(protocols).index(p)]['models']
            b=json.loads((ROOT/'models/oof_residual_correction_results_20261213.json').read_text())[list(protocols).index(p)]['models']
            for k,ref in [('strict',a['reference_strict_nested_oof_correction']),('historique',a['reference_current_oof_correction']),('base',b['base'])]:
                pred=np.full(len(T),np.nan)
                for j in range(1,6):
                    with np.load(D/f'brut_{p}_{j}.npz') as f: pred[f['idx']]=f[k]
                score=np.abs(Y-pred).mean()
                print('check',p,k,score,ref['mae'],flush=True)
                assert abs(score-ref['mae'])<.001

if __name__=='__main__': main()
