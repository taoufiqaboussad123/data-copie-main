"""Verify frozen P32 outputs and input provenance. No fitting."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float)
checks={}
for name,path in [('implicit',OUT),('explicit',OUT/'explicit')]:
    info=json.loads((path/'run_info.json').read_text())
    assert info['train_sha256']==sha(ROOT/'data/train.csv')
    assert info['script_sha256']==sha(OUT/'run.py')
    assert info['protocol_sha256']==sha(path/'PROTOCOLE.md')
    assert info['reserved_seeds_used']==[]
    with np.load(path/'oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],np.arange(len(d)))
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        assert np.allclose(z['blend75'],.75*z['s9']+.25*z['cat_native'],rtol=0,atol=1e-12)
        assert np.allclose(z['blend50'],.5*z['s9']+.5*z['cat_native'],rtol=0,atol=1e-12)
        for k in ('hgb','cat_native','cat_onehot'):
            assert np.isfinite(z[k]).all() and (z[k]>=0).all()
            assert (z[k][d.price_firm.eq(1).to_numpy()]==0).all()
        scores=json.loads((path/'results.json').read_text())['scores']
        for k,v in scores.items(): assert abs(abs(y-z[k]).mean()-v['mae'])<1e-12
    checks[name]='passed'
assert not any(v['selected'] for v in json.loads((OUT/'combined_results.json').read_text())['contrasts'].values())
files=[p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.json']
files += [ROOT/'data/train.csv',ROOT/'research/campagne_p31/oof_aligned.npz',
          ROOT/'research/campagne_p31/results.json',ROOT/'research/campagne_p30/oof_aligned.npz']
manifest=dict(checks=checks,seed=220319,reserved_seeds_used=[],
    sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)})
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Audit réussi',checks,'empreintes',len(files))
