"""Frozen S8 recipe. No tuning, external data, upload or Git operations."""
from pathlib import Path
import hashlib, json, sys, time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from kit.data import DATA
from kit.research_missingness_local_20261213 import HGB_PARAMS, RESIDUAL_PARAMS, prep_dense
from research.campagne_01 import validation as val
from research.campagne_01.distribution import inner_splits
from research.campagne_p9 import run_lambda_screen as s5
from research.campagne_p20 import run_p20a as pa, run_p20d as pd20

OUT = Path(__file__).resolve().parent
SEED = 170319
TRAIN_SHA = 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
TEST_SHA = '16fb354440f41216043d00b0fd4933fba2c4533d6dee06e96350363db2b90241'
SUB = ROOT / 'submissions/submission8_blend_AD.csv'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def predict(tr, query, fold, mode):
    """Same fold seed schedule as P20-A/D; query targets always masked."""
    q = query.copy(deep=True); q['discount'] = np.nan
    offset = pd20.OFFSET if mode == 'diversified' else 0
    def features(a, b, seed, inside):
        if mode == 'A':
            x, v = val.features(a, b, 'deux', seed, False, inside)
            (aa, ba, ga), (aq, bq, gq), _ = pa.ridge_components(a, b, seed+37, 3 if inside else 5)
            return pa.attach(x, aa, ba, ga, 'S5_A_plus_B'), pa.attach(v, aq, bq, gq, 'S5_A_plus_B')
        x, v = pd20.features(a, b, seed, inside, offset)
        x['marge_aux'], v['marge_aux'], _ = s5.ridge_lambda(a, b, seed+37+offset, False, 3 if inside else 5, 1.)
        return x, v

    x, v = features(tr, q, SEED+100*fold, False)
    a, b = prep_dense(x, v)
    flex = np.flatnonzero(tr.price_firm.to_numpy() == 0)
    model = HistGradientBoostingRegressor(**dict(HGB_PARAMS, random_state=SEED+fold))
    model.fit(a[flex], tr.discount.to_numpy(float)[flex])
    base = np.maximum(0, model.predict(b)); base[q.price_firm.to_numpy() == 1] = 0.
    parts = []
    for j, (ia, ib) in enumerate(inner_splits(tr.iloc[flex], SEED+707+fold+offset, False, 3)):
        ti = tr.iloc[flex[ia]].copy(); hi = tr.iloc[flex[ib]].copy(); hi['discount'] = np.nan
        xf, xv = features(ti, hi, SEED+10000*fold+j, True)
        ai, bi = prep_dense(xf, xv)
        mi = HistGradientBoostingRegressor(**dict(HGB_PARAMS, random_state=SEED+fold*1000+j))
        mi.fit(ai, ti.discount.to_numpy(float))
        meta = xv[val.cols].copy(); meta['base_oof_prediction'] = np.maximum(0, mi.predict(bi))
        meta.index = flex[ib]; parts.append(meta)
    meta = pd.concat(parts).sort_index()
    assert np.array_equal(meta.index.to_numpy(), flex)
    return val.correction(meta, v, tr.discount.to_numpy(float)[flex], base, SEED+fold)

def main():
    start = time.perf_counter()
    assert sha(DATA/'train.csv') == TRAIN_SHA and sha(DATA/'test.csv') == TEST_SHA
    tr = pd.read_csv(DATA/'train.csv'); te = pd.read_csv(DATA/'test.csv')
    assert len(tr) == 5000 and len(te) == 3000 and tr.id.is_unique and te.id.is_unique
    targets = [SUB, OUT/'parity.json', OUT/'manifest.json', OUT/'branch_predictions.npz']
    if any(p.exists() for p in targets):
        raise FileExistsError('Refusing to overwrite S8 artifacts')
    # Check all three implementations against the archived first development fold.
    it, iv = next(KFold(5, shuffle=True, random_state=SEED).split(tr))
    with np.load(ROOT/'research/campagne_p20/p20a_oof_aligned.npz', allow_pickle=False) as z:
        assert np.array_equal(z['idx'], np.arange(len(tr)))
        expected_a = z['S5_A_plus_B'][iv].copy(); expected_old = z['S5_Gnet'][iv].copy()
    with np.load(ROOT/'research/campagne_p20/p20d_oof.npz', allow_pickle=False) as z:
        assert np.array_equal(z['idx'], np.arange(len(tr)))
        expected_new = z['new'][iv].copy()
    checks = {}
    for mode, expected in [('A', expected_a), ('historical', expected_old), ('diversified', expected_new)]:
        actual = predict(tr.iloc[it], tr.iloc[iv], 1, mode)
        checks[mode] = float(np.max(np.abs(actual-expected)))
        print('parity', mode, checks[mode], flush=True)
        if not np.isfinite(actual).all() or checks[mode] > 1e-9:
            raise AssertionError(f'Archived fold parity failed: {mode} {checks[mode]}')
    (OUT/'parity.json').write_text(json.dumps({'seed':SEED,'fold':1,'max_abs_diff':checks,'status':'PASS'}, indent=2), encoding='utf-8')
    pred = {}
    for mode in ('A', 'historical', 'diversified'):
        pred[mode] = predict(tr, te, 1, mode)
        print('full fit', mode, 'seconds', round(time.perf_counter()-start, 1), flush=True)
    final = (pred['A'] + (pred['historical']+pred['diversified'])/2)/2
    assert np.isfinite(final).all() and ((final >= 0) & (final <= 100)).all()
    assert (final[te.price_firm.eq(1).to_numpy()] == 0).all()
    sample = pd.read_csv(DATA/'sample_submission.csv')
    assert np.array_equal(te.id.to_numpy(), sample.id.to_numpy())
    sub = pd.DataFrame({'id':te.id, 'discount':final})
    sub.to_csv(SUB, index=False, float_format='%.17g')
    reread = pd.read_csv(SUB, float_precision='round_trip')
    assert list(reread.columns) == ['id','discount'] and np.array_equal(reread.id, te.id)
    assert reread.id.is_unique and np.array_equal(reread.discount.to_numpy(), final)
    np.savez_compressed(OUT/'branch_predictions.npz', id=te.id.to_numpy(dtype=str), **pred)
    paths = [SUB, OUT/'prepare.py', OUT/'parity.json', OUT/'branch_predictions.npz', DATA/'train.csv', DATA/'test.csv', DATA/'sample_submission.csv', ROOT/'kit/check_submission.py', ROOT/'research/campagne_p20/run_p20a.py', ROOT/'research/campagne_p20/run_p20d.py']
    manifest = {'recipe':'(A + (historical + diversified)/2)/2', 'weights':{'A':.5,'historical':.25,'diversified':.25},
        'seed':SEED,'full_fit_fold_convention':1,'diversified_partition_offset':pd20.OFFSET,
        'hgb_params':dict(HGB_PARAMS, random_state=SEED+1),'residual_params':dict(RESIDUAL_PARAMS, random_state=SEED+1),
        'ridge':{'alpha':1.5,'solver':'lsqr','tol':1e-6,'outer_folds':5,'inner_folds':3},
        'market':{'objective':'regression_l1','n_estimators':350,'num_leaves':20,'learning_rate':.03,'min_child_samples':35,'reg_lambda':5,'n_jobs':4},
        'train_rows':len(tr),'test_rows':len(te),'parity_max_abs_diff':checks,'seconds':time.perf_counter()-start,
        'reserved_seeds_used':[], 'external_data':False,'pretrained_models':False,
        'sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths}}
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('S8 prepared', SUB, flush=True)

if __name__ == '__main__':
    main()
