"""Parity diagnostic only: import historical worker before numerical libraries."""
from pathlib import Path
import sys
import json
import hashlib

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from research.campagne_p83_quater import run as historical

np, pd, b = historical.np, historical.pd, historical.b
seed, fold = 84471613, 1
d = historical.load()
source = ROOT / 'research/campagne_p83_quater_reprise' / f'fold_{seed}_{fold}.npz'
with np.load(source, allow_pickle=False) as z:
    it, iv = z['train_idx'], z['idx']
    assert np.array_equal(d.id.iloc[iv].to_numpy(dtype=str), z['id'])
    tr = d.iloc[it].copy().reset_index(drop=True)
    q = d.iloc[iv].copy().reset_index(drop=True)
    q['discount'] = np.nan
    ext = b.p28.raw(tr, q, fold)
    flex = q.price_firm.eq(0).to_numpy()
    check = z['S11'].copy()
    check[flex] = b.quantile(ext, z['local_level'])[flex]
    diff = np.abs(check - z['T3'])
    with np.load(OUT / 'exact_run' / f'cdf_{seed}_{fold}.npz', allow_pickle=False) as first:
        change = {k: float(np.max(np.abs(first[k]-ext[k]))) for k in ext}
    result = dict(seed=seed, fold=fold, n=len(q), parity_max=float(diff.max()),
                  parity_mean=float(diff.mean()), discrepancies=int((diff >= 1e-8).sum()),
                  historical_n_jobs=b.p22.PARAMS['n_jobs'],
                  difference_from_first_cdf=change, passed=bool(diff.max()<1e-8))
    np.savez_compressed(OUT/'cdf_retry_historical_import.npz', idx=iv, train_idx=it,
                        T3_reconstructed=check, **ext)
    (OUT/'retry_historical_import.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result, indent=2), flush=True)
    if not result['passed']:
        sys.exit(1)
