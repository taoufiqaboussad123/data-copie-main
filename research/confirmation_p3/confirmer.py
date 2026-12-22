"""Confirmation P3. Aucune sélection, aucun accès aux lignes de test."""
from pathlib import Path
import sys, json, hashlib, platform, time
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
C=D.parent/'campagne_01'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    prev=json.loads((C/'versions.json').read_text())
    hashes=json.loads((C/'bilan/empreintes.json').read_text())
    files={C/k:hashes[k] for k in ('validation.py','decote.py','distribution.py','temoin.py')}
    for k,h in prev['sha256'].items():
        k=k.replace(chr(92),'/')
        if k=='data/train.csv' or k in ['kit/'+s+'.py' for s in ('research_missingness_local_20261213',
            'research_features','research_four_hypotheses','research_advanced_candidates','data')]:
            files[ROOT/k]=h
    assert len(files)==10
    for f,h in files.items(): assert sha(f)==h,f
    return {f.relative_to(ROOT).as_posix():h for f,h in files.items()},prev['runtime']
hashes,versions=verify()
from research.campagne_01 import validation as val, decote as dec, temoin
from research.campagne_01.distribution import inner_splits
import sklearn,lightgbm,numpy as np,pandas as pd
assert versions==[platform.python_version(),sklearn.__version__,lightgbm.__version__,pd.__version__,np.__version__]
assert val.T is temoin.T and val.Y is temoin.Y
seeds=(731,1907)
def splits(seed):
    assert seed in seeds
    val.protocols[str(seed)]=(seed,False)
    return val.partitions(str(seed))
def check_inner(df,seed,n):
    held=[]
    for a,b in inner_splits(df,seed,False,n):
        assert not np.intersect1d(df.index[a],df.index[b]).size
        held.extend(b)
    assert np.array_equal(np.sort(held),np.arange(len(df)))
def evaluate(seed,fold,i,v,masked):
    assert np.array_equal(np.sort(np.r_[i,v]),np.arange(len(val.T)))
    tr=val.T.iloc[i]
    check_inner(tr,seed+100*fold+37,5)
    flex=tr[tr.price_firm.eq(0)]
    check_inner(flex,seed+707+fold,3)
    for j,(a,b) in enumerate(inner_splits(flex,seed+707+fold,False,3)):
        check_inner(flex.iloc[a],seed+10000*fold+j+37,3)
        check_inner(flex.iloc[a],seed+10000*fold+j,3)
    orig=val.Y[v].copy()
    backing=val.Y
    val.Y=temoin.Y=dec.Y=backing.copy()
    if masked:
        val.T.loc[v,'discount']=np.nan
        val.Y[v]=np.nan
        assert val.T.iloc[v].discount.isna().all() and np.isnan(temoin.Y[v]).all()
        assert np.isfinite(val.Y[i]).all()
    try:
        start=time.perf_counter()
        # Utiliser les fonctions gelées telles quelles, ignorer les autres sorties historiques.
        ref=val.run(str(seed),fold,i,v,'brut')
        candidate=dec.compare(str(seed),fold,i,v,dec.ridge,dec.arms)
        assert np.array_equal(v,ref['idx']) and np.array_equal(v,candidate['idx'])
        result=dict(idx=v,strict=ref['strict'],decote_net=candidate['decote_net'],
            sec_ref=ref['strict_sec'],sec_net=candidate['decote_net_sec'],elapsed=time.perf_counter()-start)
        for k in ['strict','decote_net']:
            assert np.isfinite(result[k]).all() and (result[k]>=0).all()
            assert (result[k][val.T.price_firm.to_numpy()[v]==1]==0).all()
        return result
    finally:
        val.T.loc[v,'discount']=orig
        val.Y=temoin.Y=dec.Y=backing
        assert np.array_equal(val.T.discount.to_numpy(),val.Y)

if __name__=='__main__':
    seed=int(sys.argv[1])
    replay='replay' in sys.argv
    sp=splits(seed)
    assert np.array_equal(np.sort(np.concatenate([v for i,v in sp])),np.arange(5000))
    for fold,(i,v) in enumerate(sp,1):
        if replay and fold!=1: continue
        path=D/f'oof_{seed}_{fold}.npz'
        if not replay and path.exists(): continue
        result=evaluate(seed,fold,i,v,not replay)
        if replay:
            with np.load(path) as z:
                delta={k:float(np.max(abs(z[k]-result[k]))) for k in ['strict','decote_net']}
                assert np.array_equal(z['idx'],v) and max(delta.values())<1e-10
            with (D/f'replay_{seed}.json').open('x') as f: json.dump(dict(seed=seed,fold=fold,max_abs_diff=delta,elapsed=result['elapsed']),f)
        else: val.save(path,**result)
        print(seed,fold,replay,round(result['elapsed'],2),flush=True)
    assert verify()[0]==hashes
