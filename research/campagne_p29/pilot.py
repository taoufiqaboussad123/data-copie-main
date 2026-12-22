"""Technical pilot, strictly inside outer training fold 1."""
from common import *
import time
from sklearn.model_selection import KFold

def main():
    target = OUT/'pilot.json'
    if target.exists():
        raise FileExistsError(target)
    start = time.perf_counter(); deadline = start+480
    d = load()
    it, iv = next(KFold(5, shuffle=True, random_state=220319).split(d))
    ia, ib = next(KFold(5, shuffle=True, random_state=290001).split(it))
    tr, va = d.iloc[it[ia]].copy(), d.iloc[it[ib]].copy()
    assert not set(it[ia]) & set(iv) and not set(it[ib]) & set(iv)
    _, X, W, V, U, identity = matrices(tr, va, 101)
    y, vy = tr.discount.to_numpy(float), va.discount.to_numpy(float)
    models = [Distribution(mode).fit(X, W, y, deadline) for mode in ('censored', 'truncated')]
    results = dict(seconds=time.perf_counter()-start, train=len(tr), validation=len(va),
        identity_error=identity, models={m.mode:m.info for m in models},
        tail_nll={m.mode:nll(m,V,U,vy,'truncated') for m in models},
        internal_seed=290001, outer_fold=1, external_rows_used=0)
    results['estimated_full_seconds_with_margin'] = 1.2*5*1.6*results['seconds']
    results['estimated_total_seconds'] = results['seconds']+results['estimated_full_seconds_with_margin']+30
    results['go'] = results['estimated_total_seconds'] <= 2100
    target.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2), flush=True)

if __name__ == '__main__':
    main()
