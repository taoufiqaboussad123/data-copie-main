"""Verify frozen S9 and its fixed-weight development counterpart, without fitting."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    m=json.loads((ROOT/'research/submission9/manifest.json').read_text(encoding='utf-8'))
    for name,h in m['sha256'].items(): assert sha(ROOT/name)==h, name
    d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float)
    s=np.full(len(y),np.nan); p=s.copy(); proc=s.copy(); folds=np.zeros(len(y),int)
    for f,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        with np.load(ROOT/f'research/campagne_p22/fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); s[iv]=z['s8']; p[iv]=z['shared']
        with np.load(ROOT/f'research/campagne_p25bis/final_fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv) and np.array_equal(z['s8'],s[iv])
            proc[iv]=z['selected']
        folds[iv]=f
    with np.load(ROOT/'research/campagne_p26/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],np.arange(len(y))) and np.array_equal(z['fold'],folds)
        assert np.allclose(z['s8_p22_p25bis'],.5*s+.25*p+.25*proc,atol=1e-12,rtol=0)
        adaptive=z['s8_p22_p25bis'].copy()
    fixed=.75*s+.25*p
    with np.load(ROOT/'research/submission9/predictions.npz',allow_pickle=False) as z:
        sub=.5*z['s8']+.25*z['p22_shared']+.25*z['p25bis']
        effective=.75*z['s8']+.25*z['p22_shared']
        diff=float(abs(z['p25bis']-z['s8']).max())
    sent=pd.read_csv(ROOT/'submissions/submission9_blend_p26.csv',float_precision='round_trip')
    test=pd.read_csv(ROOT/'data/test.csv',usecols=['id'])
    assert np.array_equal(sent.id,test.id) and np.array_equal(sent.discount,sub)
    result=dict(s8_mae=float(abs(y-s).mean()),p22_mae=float(abs(y-p).mean()),
        fixed_s9_mae=float(abs(y-fixed).mean()),adaptive_p26_mae=float(abs(y-adaptive).mean()),
        full_alpha=m['p25bis_alpha'],full_bis_s8_max_difference=diff,
        full_fixed_max_difference=float(abs(sub-effective).max()),submitted_exact_rows=len(sub),
        fold_mae=[float(abs(y[folds==f]-fixed[folds==f]).mean()) for f in range(1,6)],
        train_sha256=sha(ROOT/'data/train.csv'),submission_sha256=sha(ROOT/'submissions/submission9_blend_p26.csv'),
        reserved_seeds_used=[])
    assert abs(result['fixed_s9_mae']-3.09992)<.000005
    assert m['p25bis_alpha']==1.5 and diff<1e-9
    (OUT/'phase0.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
