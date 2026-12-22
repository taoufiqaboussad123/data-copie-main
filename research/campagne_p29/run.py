"""Frozen five-fold P29 comparison. Saves each outer fold immediately."""
from common import *
import time
from sklearn.model_selection import KFold

LEVELS = np.array([.05,.10,.20,.35,.50,.65,.80,.90,.95])

def main():
    pilot = json.loads((OUT/'pilot.json').read_text(encoding='utf-8'))
    assert pilot['go'] and all(v['success'] for v in pilot['models'].values())
    if list(OUT.glob('fold_*.npz')):
        raise FileExistsError('P29 fold outputs already exist')
    start = time.perf_counter(); deadline = start + 2100 - pilot['seconds'] - 30
    d = load(); records = []
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        if time.perf_counter() > deadline:
            raise TimeoutError('P29 budget exhausted')
        t0 = time.perf_counter(); tr = d.iloc[it].copy(); va = d.iloc[iv].copy()
        with np.load(ROOT/f'research/campagne_p22/fold_{fold}.npz', allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            s8, p22med, p0, pm = [z[k].copy() for k in ('s8','shared','p0_shared','pm_shared')]
        design, X, W, V, U, identity = matrices(tr, va, fold)
        y = tr.discount.to_numpy(float)
        c = Distribution('censored').fit(X,W,y,deadline)
        t = Distribution('truncated').fit(X,W,y,deadline)
        pc = c.predict(V,U,p0)
        pcs = c.predict(V,U,p0,pm)
        pt = t.predict(V,U,p0,pm)
        s9 = .75*s8+.25*p22med
        preds = dict(s8=s8, p22=p22med, s9=s9, censored=pc, censored_split=pcs, truncated=pt,
            mix_c=.75*s8+.25*pc, mix_cs=.75*s8+.25*pcs, mix_t=.75*s8+.25*pt,
            p0=p0, pm=pm, cm=c.min_probability(V,U),
            cq=c.tail_quantiles(V,U,LEVELS), tq=t.tail_quantiles(V,U,LEVELS))
        assert all(np.isfinite(v).all() for v in preds.values())
        info = dict(fold=fold, seconds=time.perf_counter()-t0, identity_error=identity,
            censored=c.info, truncated=t.info, censored_params=c.params.tolist(),
            truncated_params=t.params.tolist(), numeric_median=design.med.tolist(),
            numeric_std=design.std.tolist(), categorical_columns=design.cats,
            dimension=X.shape[1], scale_dimension=W.shape[1],
            tail_nll_c=nll(c,V,U,va.discount.to_numpy(float),'truncated'),
            tail_nll_t=nll(t,V,U,va.discount.to_numpy(float),'truncated'))
        np.savez_compressed(OUT/f'fold_{fold}.npz',idx=iv,**preds)
        (OUT/f'fold_{fold}.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        records.append(info['seconds'])
        print('pli',fold,'secondes',round(records[-1],2),flush=True)
    info = dict(seed=220319, seconds=time.perf_counter()-start, pilot_seconds=pilot['seconds'],
        fold_seconds=records, train_sha256=p22.TRAIN_SHA, reserved_seeds_used=[],
        script_sha256=sha(OUT/'run.py'), model_sha256=sha(OUT/'model.py'),
        protocol_sha256=sha(OUT/'PROTOCOLE.md'), levels=LEVELS.tolist())
    (OUT/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')

if __name__ == '__main__':
    main()
