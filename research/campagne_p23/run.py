"""P23 fixed nested experiments. Reuses only aligned P22 S8 OOF as a baseline."""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4' if k=='OMP_NUM_THREADS' else '1'
from pathlib import Path
import hashlib, json, sys, time
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from kit.research_missingness_local_20261213 import HGB_PARAMS, prep_dense
from research.campagne_01 import validation as val
from research.campagne_01.distribution import inner_splits
from research.campagne_p20 import run_p20a as pa
from research.submission8.prepare import predict as canonical_a
from research.campagne_p23 import hierarchy as h

OUT=Path(__file__).resolve().parent
SEED=170319  # historical internal S8 seed schedule
OUTER_SEED=220319
TRAIN_SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
LIMIT=3000
NAMES=('old','hier','uncertain','adjusted')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(deadline):
    if time.perf_counter()>deadline: raise TimeoutError('P23 budget exhausted')

def features(tr,q,seed,inside,deadline):
    check(deadline); q=q.copy(deep=True); q['discount']=np.nan
    x,b=val.features(tr,q,'deux',seed,False,inside)
    (a,c,g),(aq,cq,gq),err=pa.ridge_components(tr,q,seed+37,3 if inside else 5)
    oldx=pa.attach(x,a,c,g,'S5_A_plus_B'); oldb=pa.attach(b,aq,cq,gq,'S5_A_plus_B')
    hf,hq=h.crossfit(tr,q,seed+50000,3 if inside else 5,deadline)
    def attach(base,z,variant):
        zf=base.copy(deep=True); zf['aux_A']=z[:,0]; zf['aux_B']=z[:,8] if variant=='adjusted' else z[:,1]
        if variant!='hier':
            for j,col in enumerate(('valuation_dispersion','valuation_instability','comparable_count',
                                     'comparable_neff','comparable_distance','valuation_reliability'),2):
                zf[col]=z[:,j]
        return zf
    pairs={'old':(oldx,oldb)}
    for name in ('hier','uncertain','adjusted'):
        pairs[name]=(attach(x,hf,name),attach(b,hq,name))
    return pairs,hq

def fit(tr,q,fold,deadline):
    pairs,hq=features(tr,q,SEED+100*fold,False,deadline)
    flex=np.flatnonzero(tr.price_firm.to_numpy()==0); y=tr.discount.to_numpy(float)
    bases={}; parts={k:[] for k in NAMES}
    for k,(x,b) in pairs.items():
        check(deadline); a,c=prep_dense(x,b)
        m=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold)).fit(a[flex],y[flex])
        p=np.maximum(0,m.predict(c)); p[q.price_firm.to_numpy()==1]=0.; bases[k]=p
    for j,(ia,ib) in enumerate(inner_splits(tr.iloc[flex],SEED+707+fold,False,3)):
        check(deadline); ti=tr.iloc[flex[ia]].copy(); qi=tr.iloc[flex[ib]].copy(); qi['discount']=np.nan
        sub,_=features(ti,qi,SEED+10000*fold+j,True,deadline)
        for k,(x,b) in sub.items():
            check(deadline); a,c=prep_dense(x,b)
            m=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold*1000+j)).fit(a,ti.discount.to_numpy(float))
            meta=b[val.cols].copy(); meta['base_oof_prediction']=np.maximum(0,m.predict(c))
            meta.index=flex[ib]; parts[k].append(meta)
    out={}
    for k,(_,b) in pairs.items():
        meta=pd.concat(parts[k]).sort_index(); assert np.array_equal(meta.index.to_numpy(),flex)
        out[k]=val.correction(meta,b,y[flex],bases[k],SEED+fold)
    return out,hq

def main():
    start=time.perf_counter(); deadline=start+LIMIT
    path=ROOT/'data/train.csv'; assert sha(path)==TRAIN_SHA
    if list(OUT.glob('fold_*.npz')) or (OUT/'run_info.json').exists():
        raise FileExistsError('P23 outputs already exist; preserve them before a new run')
    d=pd.read_csv(path); assert len(d)==5000 and d.id.is_unique
    parity=None; times=[]; sources={}
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=OUTER_SEED).split(d),1):
        check(deadline); t0=time.perf_counter(); tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        p22=ROOT/f'research/campagne_p22/fold_{fold}.npz'; sources[str(p22.relative_to(ROOT)).replace('\\','/')]=sha(p22)
        with np.load(p22,allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); baseline=z['s8'].copy()
        result,hq=fit(tr,q,fold,deadline)
        if fold==1:
            expected=canonical_a(tr,q,fold,'A'); parity=float(np.max(abs(expected-result['old'])))
            if parity>1e-9: raise AssertionError(f'Canonical A parity failed {parity}')
        pred={k:baseline+.5*(result[k]-result['old']) for k in ('hier','uncertain','adjusted')}
        pred['blend']=(baseline+pred['uncertain'])/2
        assert all(np.isfinite(v).all() for v in pred.values()) and np.isfinite(hq).all()
        np.savez_compressed(OUT/f'fold_{fold}.npz',idx=iv,s8=baseline,**pred,diagnostics=hq)
        times.append(time.perf_counter()-t0)
        yy=d.discount.to_numpy(float)[iv]
        print('fold',fold,'seconds',round(times[-1],1),'mae',*[round(float(abs(yy-v).mean()),5) for v in (baseline,*pred.values())],flush=True)
    info={'outer_seed':OUTER_SEED,'internal_s8_seed':SEED,'train_sha256':TRAIN_SHA,'p22_sha256':sources,
          'script_sha256':sha(Path(__file__)),'hierarchy_sha256':sha(OUT/'hierarchy.py'),
          'protocol_sha256':sha(OUT/'PROTOCOLE.md'),'canonical_a_max_abs_diff_fold1':parity,
          'fold_seconds':times,'seconds':time.perf_counter()-start,'reserved_seeds_used':[],
          'external_data':False,'pretrained_models':False}
    (OUT/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')

if __name__=='__main__': main()
