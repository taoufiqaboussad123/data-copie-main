"""P64: frozen S11 recipe with full internal seed offsets, development fold 1."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name] = '4' if name == 'OMP_NUM_THREADS' else '1'
from pathlib import Path
import hashlib, json, time, sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from kit.research_missingness_local_20261213 import HGB_PARAMS, prep_dense
from research.campagne_01 import validation as val
from research.campagne_01.distribution import inner_splits
from research.campagne_p9 import run_lambda_screen as s5
from research.campagne_p20 import run_p20a as pa, run_p20d as pd20
from research.campagne_p22 import run as p22
from research.campagne_p45.run import predict as geo

OUT = Path(__file__).resolve().parent
OFFSETS = [0, 2000006, 3000009, 4000012]
TRAIN_SHA = 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'

def check(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError('P64 time budget exhausted')

def s8_branch(tr, q, fold, mode, delta, deadline):
    original = pd20.OFFSET if mode == 'diversified' else 0
    def features(a,b,seed,inside):
        if mode == 'A':
            x,v = val.features(a,b,'deux',seed+delta,False,inside)
            (aa,ba,ga),(aq,bq,gq),_ = pa.ridge_components(a,b,seed+37+delta,3 if inside else 5)
            return pa.attach(x,aa,ba,ga,'S5_A_plus_B'),pa.attach(v,aq,bq,gq,'S5_A_plus_B')
        x,v = pd20.features(a,b,seed+delta,inside,original)
        x['marge_aux'],v['marge_aux'],_ = s5.ridge_lambda(a,b,seed+37+original+delta,False,3 if inside else 5,1.)
        return x,v
    check(deadline)
    seed = 170319
    x,v = features(tr,q,seed+100*fold,False)
    a,b = prep_dense(x,v)
    flex = np.flatnonzero(tr.price_firm.to_numpy()==0)
    m = HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=seed+fold+delta))
    m.fit(a[flex],tr.discount.to_numpy(float)[flex])
    base = np.maximum(0,m.predict(b)); base[q.price_firm.to_numpy()==1] = 0.
    parts = []
    for j,(ia,ib) in enumerate(inner_splits(tr.iloc[flex],seed+707+fold+original+delta,False,3)):
        check(deadline)
        ti=tr.iloc[flex[ia]].copy(); hi=tr.iloc[flex[ib]].copy(); hi['discount']=np.nan
        xf,xv=features(ti,hi,seed+10000*fold+j,True)
        ai,bi=prep_dense(xf,xv)
        mi=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=seed+fold*1000+j+delta))
        mi.fit(ai,ti.discount.to_numpy(float))
        meta=xv[val.cols].copy(); meta['base_oof_prediction']=np.maximum(0,mi.predict(bi))
        meta.index=flex[ib]; parts.append(meta)
    meta=pd.concat(parts).sort_index()
    assert np.array_equal(meta.index.to_numpy(),flex)
    return val.correction(meta,v,tr.discount.to_numpy(float)[flex],base,seed+fold+delta)

def shared(tr,q,fold,delta,deadline):
    seed=p22.SEED+100*fold+delta
    a,b=val.features(tr,q,'deux',seed,False,False)
    (at,bt,gt),(aq,bq,gq),err=pa.ridge_components(tr,q,seed+37,5)
    assert err <= pa.TOL
    a=pa.attach(a,at,bt,gt,'S5_A_plus_B'); b=pa.attach(b,aq,bq,gq,'S5_A_plus_B')
    for frame in (a,b):
        dealer=frame.seller_type.eq('dealer').astype(float); private=frame.seller_type.eq('private').astype(float)
        photos=frame.n_photos.astype(float); firm=frame.price_firm.astype(float)
        frame['dealer_photos']=dealer*photos; frame['private_photos']=private*photos
        frame['dealer_photos_firm']=dealer*photos*firm; frame['private_photos_firm']=private*photos*firm
    # Isolate the module's seed change and restore it even on failure.
    old=p22.SEED
    try:
        p22.SEED=old+delta
        result,_,_=p22.distribution(a,b,tr.discount.to_numpy(float),np.ones(len(tr),bool),fold,1,deadline)
    finally:
        p22.SEED=old
    return result

def predict(tr,q,delta,deadline):
    branches=[]
    for mode in ('A','historical','diversified'):
        check(deadline)
        branches.append(s8_branch(tr,q,1,mode,delta,deadline))
    s8=(branches[0]+(branches[1]+branches[2])/2)/2
    check(deadline)
    s9=.75*s8+.25*shared(tr,q,1,delta,deadline)
    return geo(tr,q,s9)['adaptive']

def main():
    start=time.perf_counter(); deadline=start+875
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==TRAIN_SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages')
    assert len(d)==5000 and d.id.is_unique
    it,iv=next(KFold(5,shuffle=True,random_state=220319).split(d))
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        assert np.array_equal(np.flatnonzero(z['fold']==1),iv)
        historical=z['adaptive'][iv].copy()
    tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
    for delta in OFFSETS:
        check(deadline); t=time.perf_counter()
        p=predict(tr,q,delta,deadline)
        assert np.isfinite(p).all() and ((p>=0)&(p<=100)).all()
        np.savez_compressed(OUT/f'seed_{delta}.npz',idx=iv,pred=p)
        if delta==0:
            diff=float(np.max(abs(p-historical)))
            print('historical parity max',diff,flush=True)
            if diff>1e-9: raise AssertionError(f'Historical parity failed: {diff}')
        print('completed offset',delta,'seconds',round(time.perf_counter()-t,1),flush=True)
    print('total seconds',round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4): main()
