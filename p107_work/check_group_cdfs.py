"""Read-only verification of the already fitted P106 group CDFs (not P83)."""
import json, ast
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
WORK=Path(__file__).resolve().parent
base=pd.read_csv(ROOT/'deliverables/P106/P106_grouped_oof.csv').set_index('idx')
jobs=json.loads((ROOT/'deliverables/P106/group_folds.json').read_text());rows=[]
for j in jobs:
    f=j['fold'];it=np.asarray(j['train_idx']);iv=np.asarray(j['valid_idx'])
    with np.load(ROOT/f'p106_work/group_cdf_{f}.npz',allow_pickle=False) as z:
        assert np.array_equal(z['it'],it) and np.array_equal(z['iv'],iv)
        grid=z['grid'];F=z['pool_control'].astype(float);H=z['hurdle_control'].astype(float);C=z['censored_control'].astype(float)
        assert np.isfinite(F).all() and np.isfinite(H).all() and np.isfinite(C).all()
        pool_error=float(np.max(np.abs(F-.5*(H+C))))
        F=np.maximum.accumulate(F,axis=1)
        med=np.array([0. if r[0]>=.5 else .3 if r[1]>=.5 else np.interp(.5,r[1:],grid[1:]) for r in F])
        median_error=float(np.max(np.abs(med-base.loc[iv,'pool_control'].to_numpy())))
        rows.append(dict(fold=f,n=len(iv),pool_max_abs=pool_error,median_max_abs=median_error,median_pass=median_error<1e-4))
ast.parse((WORK/'catboost_hurdle.py').read_text(encoding='utf8'))
pd.DataFrame(rows).to_csv(WORK/'group_cdf_integrity.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
