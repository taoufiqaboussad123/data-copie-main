"""P34 pilot and five-fold evaluation. No external resources."""
from research.campagne_p34 import pipeline as m
from pathlib import Path
import hashlib, json, sys, time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from kit.data import DATA
from research.submission8 import prepare as s8

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
MODES=('base','tech','coh','joint','aux')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def clean_diag(d):
    return {k:v for k,v in d.items() if not isinstance(v,np.ndarray)}
def load():
    d=pd.read_csv(DATA/'train.csv'); assert len(d)==5000 and d.id.is_unique
    assert sha(DATA/'train.csv')=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    return d

def pilot(d):
    start=time.perf_counter(); it,_=next(KFold(5,shuffle=True,random_state=220319).split(d))
    ia,ib=train_test_split(it,test_size=.2,random_state=340001)
    tr=d.iloc[ia].copy(); q=d.iloc[ib].copy(); q['discount']=np.nan
    t=time.perf_counter(); b=m.bundle(tr,q,1); bundle_sec=time.perf_counter()-t
    t=time.perf_counter(); pp={k:m.fit(b,k) for k in MODES}; fit_sec=(time.perf_counter()-t)/len(MODES)
    ref=s8.predict(tr,q,1,'A'); parity=float(abs(pp['base']-ref).max())
    if parity>1e-9: raise AssertionError(f'Pilot baseline parity {parity}')
    elapsed=time.perf_counter()-start
    # Margin for larger external training and two additional reference branches.
    projected=1.5*(5*(bundle_sec+len(MODES)*fit_sec)+2*(bundle_sec+fit_sec))
    write('pilot.json',dict(seconds=elapsed,bundle_seconds=bundle_sec,fit_seconds=fit_sec,
        parity_max=parity,projected_full_seconds=projected,go=bool(projected<1100-elapsed),
        price=clean_diag(b['diag']),seed=340001))
    print('PILOT',elapsed,'projection',projected,'parity',parity,flush=True)

def full(d):
    gate=json.loads((OUT/'pilot.json').read_text()); assert gate['go']
    if list(OUT.glob('fold_*.npz')): raise FileExistsError('Existing P34 folds')
    records=[]
    with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str)); s9=z['s9'].copy(); folds=z['fold'].copy()
    for f,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        start=time.perf_counter(); assert np.array_equal(np.flatnonzero(folds==f),np.sort(iv))
        with np.load(ROOT/f'research/campagne_p22/fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            assert np.array_equal(s9[iv],.75*z['s8']+.25*z['shared'])
            old_s8=z['s8'].copy()
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        b=m.bundle(tr,q,f); a={k:m.fit(b,k) for k in MODES}
        parity=None
        if f==1:
            old=(a['base']+(s8.predict(tr,q,f,'historical')+s8.predict(tr,q,f,'diversified'))/2)/2
            parity=float(abs(old-old_s8).max())
            if parity>1e-9: raise AssertionError(f'S8 parity {parity}')
        preds={'s9':s9[iv],'a_base':a['base']}
        for k in MODES[1:]:
            preds['a_'+k]=a[k]; preds[k]=s9[iv]+.375*(a[k]-a['base'])
        preds['blend_joint']=.5*s9[iv]+.5*preds['joint']
        assert all(np.isfinite(x).all() for x in preds.values())
        diag=b['diag']; np.savez_compressed(OUT/f'fold_{f}.npz',idx=iv,**preds,
            **{c:b['u'][c].to_numpy(dtype=str) for c in b['u'].columns},
            price_gap_base=diag['query_gap_base'],price_gap_enriched=diag['query_gap_enriched'])
        records.append(dict(fold=f,seconds=time.perf_counter()-start,parity_max=parity,
            price=clean_diag(diag),subfold_price_gates=b['gates']))
        write('progress.json',records); print('FOLD',f,'seconds',round(records[-1]['seconds'],1),flush=True)
    write('run_info.json',dict(seed=220319,train_sha256=sha(DATA/'train.csv'),
        protocol_sha256=sha(OUT/'PROTOCOLE.md'),pipeline_sha256=sha(OUT/'pipeline.py'),
        technical_sha256=sha(OUT/'technical.py'),records=records,reserved_seeds_used=[]))

if __name__=='__main__':
    d=load()
    if sys.argv[1]=='pilot':
        if (OUT/'pilot.json').exists(): raise FileExistsError('pilot exists')
        pilot(d)
    else: full(d)
