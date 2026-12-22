"""Frozen S9 full-data recipe. No upload or Git operations."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4' if k=='OMP_NUM_THREADS' else '1'
from pathlib import Path
import sys, json, hashlib, time
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from research.campagne_p25 import run as r
from research.campagne_p25 import ridge_stage as h
from research.campagne_p25bis.resume import select, ALPHAS, CFG
from research.campagne_p22 import run as p22
from kit.data import DATA
from kit.check_submission import check as official_check
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
SUB=ROOT/'submissions/submission9_blend_p26.csv'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    start=time.perf_counter(); r.DEADLINE=start+1800
    if SUB.exists() or (OUT/'manifest.json').exists() or (OUT/'predictions.npz').exists():
        raise FileExistsError('S9 outputs already exist')
    s8manifest=json.loads((ROOT/'research/submission8/manifest.json').read_text(encoding='utf-8'))
    for name,expected in s8manifest['sha256'].items():
        if sha(ROOT/name)!=expected: raise AssertionError('S8 hash mismatch: '+name)
    assert sha(DATA/'train.csv')==r.TRAIN_SHA
    p22info=json.loads((ROOT/'research/campagne_p22/run_info.json').read_text(encoding='utf-8'))
    bisinfo=json.loads((ROOT/'research/campagne_p25bis/run_info.json').read_text(encoding='utf-8'))
    assert p22info['script_sha256']==sha(ROOT/'research/campagne_p22/run.py')
    assert bisinfo['script_sha256']==sha(ROOT/'research/campagne_p25bis/resume.py')
    assert p22info['train_sha256']==bisinfo['train_sha256']==r.TRAIN_SHA
    tr=pd.read_csv(DATA/'train.csv'); te=pd.read_csv(DATA/'test.csv')
    assert len(tr)==5000 and len(te)==3000 and tr.id.is_unique and te.id.is_unique
    sample=pd.read_csv(DATA/'sample_submission.csv')
    assert np.array_equal(te.id.to_numpy(),sample.id.to_numpy())
    with np.load(ROOT/'research/submission8/branch_predictions.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],te.id.to_numpy(dtype=str))
        s8=(z['A']+(z['historical']+z['diversified'])/2)/2
    old=pd.read_csv(ROOT/'submissions/submission8_blend_AD.csv',float_precision='round_trip')
    assert np.array_equal(old.id.to_numpy(),te.id.to_numpy()) and np.array_equal(old.discount.to_numpy(),s8)
    q=te.copy(); q['discount']=np.nan
    alpha,inner=select(tr,1)
    print('P25-bis full-data internal alpha',alpha,flush=True)
    bs=r.make_bundles(tr,q,1)
    rebuilt,_=r.predict(bs,CFG)
    parity=float(abs(rebuilt-s8).max())
    if parity>1e-9: raise AssertionError(f'Full S8 parity failed {parity}')
    if alpha==1.5:
        bis=rebuilt
    else:
        changed,_=h.adjusted(bs,tr,q,1,alpha); bis,_=r.predict(changed,CFG)
        del changed
    del bs
    a,b,identity=p22.features(tr,q,1)
    shared,p0,pm=p22.distribution(a,b,tr.discount.to_numpy(float),np.ones(len(tr),bool),1,1,r.DEADLINE)
    final=.5*s8+.25*shared+.25*bis
    for v in (s8,shared,bis,final):
        assert len(v)==3000 and np.isfinite(v).all() and (v>=0).all() and (v<=100).all()
    df=pd.DataFrame({'id':te.id,'discount':final})
    df.to_csv(SUB,index=False,float_format='%.17g')
    checked=official_check(SUB)
    reread=pd.read_csv(SUB,float_precision='round_trip')
    assert list(reread.columns)==['id','discount'] and len(reread)==3000 and reread.id.is_unique
    assert np.array_equal(reread.id.to_numpy(),te.id.to_numpy())
    assert np.array_equal(reread.discount.to_numpy(),final) and not reread.isna().any().any()
    np.savez_compressed(OUT/'predictions.npz',id=te.id.to_numpy(dtype=str),s8=s8,p22_shared=shared,p25bis=bis)
    files=[SUB,OUT/'prepare.py',OUT/'predictions.npz',ROOT/'research/submission8/manifest.json',
           ROOT/'research/campagne_p22/run.py',ROOT/'research/campagne_p25bis/resume.py',
           ROOT/'research/campagne_p25/run.py',ROOT/'research/campagne_p25/ridge_stage.py',
           DATA/'train.csv',DATA/'test.csv',DATA/'sample_submission.csv',ROOT/'kit/check_submission.py']
    manifest=dict(recipe='0.5*S8 + 0.25*P22_shared + 0.25*P25bis_selected',
      full_fit_fold_convention=1,weights=[.5,.25,.25],p25bis_alpha=alpha,p25bis_inner_mae=inner,
      p25bis_inner_seed=251001,p25bis_alpha_candidates=list(ALPHAS),s8_full_parity_max=parity,
      p22_ridge_identity_error=identity,p22_params=p22.PARAMS,p22_levels=p22.LEVELS.tolist(),
      s8_manifest='research/submission8/manifest.json',train_rows=5000,test_rows=3000,
      seconds=time.perf_counter()-start,reserved_seeds_used=[],external_data=False,pretrained=False,
      sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files})
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('S9 prepared and checked',SUB,flush=True)
if __name__=='__main__': main()
