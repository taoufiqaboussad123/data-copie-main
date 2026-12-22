"""Descriptive analysis of completed P28 folds only. Never fits models."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NAMES = ('s9', 'prob_cal', 'quant_cal', 'both_cal', 'limited',
         'integrated', 'cal_limited', 'combined', 'blend')
LEVELS = np.array([.05, .10, .20, .35, .50, .65, .80, .90, .95])

def main():
    files = sorted(OUT.glob('fold_*.npz'))
    if not files:
        raise RuntimeError('Aucun pli sauvegardé')
    data = pd.read_csv(ROOT / 'data/train.csv', usecols=[
        'discount', 'seller_type', 'price_firm', 'reg_year', 'km', 'n_photos'])
    blocks = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            blocks.append({k: z[k].copy() for k in z.files})
    ix = np.concatenate([z['idx'] for z in blocks])
    assert len(ix) == len(set(ix.tolist()))
    d = data.iloc[ix].reset_index(drop=True)
    z = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0] if k != 'idx'}
    fold = np.concatenate([np.full(len(b['idx']), i + 1) for i, b in enumerate(blocks)])
    y = d.discount.to_numpy(float)
    ref_loss = abs(y - z['s9'])
    L = z['raw_p0'] + (1 - z['raw_p0']) * z['raw_pm']
    firm = d.price_firm.eq(1).to_numpy()
    # Restore the preregistered unchanged S9 decision for firm prices. The
    # original fold and the uncorrected analysis remain archived separately.
    for name in NAMES[1:]:
        z[name][firm] = z['s9'][firm]
    old = d.reg_year.le(2011).to_numpy()
    missing = d.km.isna().to_numpy()
    masks = {'all': np.ones(len(y), bool), 'firm': firm, 'flex': ~firm,
             'old_flex_missing': old & ~firm & missing, 'old': old,
             'missing': missing, 'km_known': ~missing,
             'dealer_flex': d.seller_type.eq('dealer').to_numpy() & ~firm,
             'private_flex': d.seller_type.eq('private').to_numpy() & ~firm}
    for label, v in [('seller', d.seller_type.astype(str)),
                     ('photos', pd.cut(d.n_photos, [-np.inf, 2, 5, 10, np.inf]).astype(str)),
                     ('L', pd.cut(L, [0, .1, .25, .4, .5, .6, .75, 1], include_lowest=True).astype(str))]:
        for value in v.unique():
            masks[f'{label}:{value}'] = np.asarray(v == value, dtype=bool)
    rows = []
    for seg, mask in masks.items():
        if not mask.any():
            continue
        for name in NAMES:
            loss = abs(y[mask] - z[name][mask]); gain = ref_loss[mask] - loss
            rows.append(dict(segment=seg, model=name, n=int(mask.sum()),
                mae=float(loss.mean()), gain_vs_s9=float(gain.mean()),
                signed_error=float((y[mask] - z[name][mask]).mean()),
                wins=int((gain > 1e-12).sum()), losses=int((gain < -1e-12).sum())))
    pd.DataFrame(rows).to_csv(OUT / 'mesures_partielles.csv', index=False)
    def brier(p, t, mask):
        return float(np.mean((p[mask] - t[mask]) ** 2)) if mask.any() else None
    calib = []
    for version in ('raw', 'cal'):
        p0, pm, q = z[version + '_p0'], z[version + '_pm'], z[version + '_q']
        low = p0 + (1 - p0) * pm
        for label, p, target, mask in [
            ('zero', p0, y == 0, np.ones(len(y), bool)),
            ('minimal_given_positive', pm, y <= .3, y > 0),
            ('low', low, y <= .3, np.ones(len(y), bool))]:
            near = mask & (p >= .4) & (p <= .6)
            calib.append(dict(version=version, event=label, n=int(mask.sum()),
                brier=brier(p, target, mask), predicted=float(p[mask].mean()),
                observed=float(target[mask].mean()), near_half_n=int(near.sum()),
                near_half_predicted=float(p[near].mean()) if near.any() else None,
                near_half_observed=float(target[near].mean()) if near.any() else None))
        tail = y > .3
        for j, level in enumerate(LEVELS):
            calib.append(dict(version=version, event='tail_quantile', level=float(level),
                n=int(tail.sum()), coverage=float((y[tail] <= q[tail, j]).mean())))
    correlations = {}
    e0 = y - z['s9']
    for name in NAMES[1:]:
        e = y - z[name]
        correlations[name] = dict(residual_correlation=float(np.corrcoef(e0, e)[0, 1]),
                                  opposite_signs=int((e0 * e < 0).sum()))
    all_y = data.discount.to_numpy(float)
    result = dict(completed_folds=len(files), rows=len(y),
        target_profile=dict(total=len(all_y), zero=int((all_y == 0).sum()),
            exact_03=int((all_y == .3).sum()),
            strictly_between_0_and_03=int(((all_y > 0) & (all_y < .3)).sum()),
            other_below_03=int(((all_y < 0) | ((all_y > 0) & (all_y < .3))).sum()),
            seller_types={str(k): int(v) for k, v in data.seller_type.value_counts().items()}),
        full_five_fold_validation=False, fold_ids=np.unique(fold).tolist(),
        overall=[r for r in rows if r['segment'] == 'all'], calibration=calib,
        complementarity=correlations,
        inference='Un seul bloc disponible : aucun intervalle bootstrap par plis ni sélection valide.',
        fold_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (OUT / 'analyse_partielle.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['overall'], indent=2))

if __name__ == '__main__':
    main()
