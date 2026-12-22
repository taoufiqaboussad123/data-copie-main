"""Audit P60 des archives uniquement, sans entraînement ni sélection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
R = ROOT / 'research'

def read(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}

def main():
    d = pd.read_csv(ROOT / 'data/train.csv', usecols=['id', 'discount'])
    y = d.discount.to_numpy(float)
    base = read(R / 'campagne_p45/oof_aligned.npz')
    local = read(R / 'campagne_p54/oof_aligned.npz')
    assert np.array_equal(base['id'], d.id.astype(str).to_numpy())
    assert np.array_equal(local['id'], base['id'])
    assert np.array_equal(local['fold'], base['fold'])
    assert np.allclose(local['s11'], base['adaptive'], rtol=0, atol=1e-10)
    checks = []
    for j in range(1, 6):
        a = read(R / f'campagne_p22/fold_{j}.npz')
        b = read(R / f'campagne_p29/fold_{j}.npz')
        i = a['idx']
        assert np.array_equal(i, b['idx'])
        assert np.array_equal(i, np.flatnonzero(base['fold'] == j))
        p0, pm = a['p0_shared'], a['pm_shared']
        assert np.isfinite(p0).all() and np.isfinite(pm).all()
        assert ((p0 >= 0) & (p0 <= 1) & (pm >= 0) & (pm <= 1)).all()
        checks.append(dict(fold=j, n=len(i),
            p29_probability_max_diff=float(max(np.max(abs(p0-b['p0'])), np.max(abs(pm-b['pm'])))),
            s9_max_diff=float(np.max(abs(.75*a['s8']+.25*a['shared']-base['s9'][i])))))
    grouped = [read(R / f'campagne_p57/group_{j}.npz') for j in range(1, 6)]
    assert np.array_equal(np.sort(np.concatenate([g['idx'] for g in grouped])), np.arange(len(d)))
    result = dict(rows=len(d), zero=int((y == 0).sum()), atom_03=int(np.isclose(y,.3,rtol=0,atol=1e-10).sum()),
        strictly_between=int(((y > 0) & (y < .3-1e-10)).sum()), random_folds=checks,
        p54_s11_parity=True, p57_group_keys=sorted(grouped[0]),
        p57_group_probability_meaning='sign of residual, not target atom',
        p54_probability_meaning='local empirical P(Y=0), P(Y<=0.3), P(Y>=15); random folds only, flexible rows',
        nested_snapping_selection_available=False, training_runs=0, grid_evaluated=False,
        reason='No archived nested atom probabilities paired with S11 predictions for inner selection under both protocols.')
    (OUT/'audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))

if __name__ == '__main__':
    main()
