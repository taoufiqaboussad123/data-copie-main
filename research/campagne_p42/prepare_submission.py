"""Build the P42 blend from the full-fit ordinal model and the exact S9 CSV."""
from . import model
from .run import OUT, ROOT, load, save, sha

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


def main(resume_archive=False):
    start = time.perf_counter()
    output = ROOT / 'submissions/submission10_blend_s9_p42.csv'
    artifact = OUT / 'submission10_predictions.npz'
    manifest = OUT / 'submission10_manifest.json'
    if manifest.exists() or (not resume_archive and (output.exists() or artifact.exists())):
        raise FileExistsError('Submission archive already exists')

    train, s9_oof, _ = load()
    reference = 'submissions/submission9_blend_p26.csv'
    test_source = 'data/test.csv'
    s9_manifest = json.loads((ROOT / 'research/submission9/manifest.json').read_text(encoding='utf8'))
    p42_manifest = json.loads((OUT / 'manifest.json').read_text(encoding='utf8'))
    for path in (reference, test_source):
        assert sha(ROOT / path) == s9_manifest['sha256'][path], path
    for path in ('model.py', 'run.py', 'oof_aligned.npz'):
        assert sha(OUT / path) == p42_manifest['artifacts'][path], path
    for path, expected in p42_manifest['sources'].items():
        assert sha(ROOT / path) == expected, path

    firm_oof = train.price_firm.eq(1).to_numpy()
    with np.load(OUT / 'oof_aligned.npz', allow_pickle=False) as oof:
        assert np.array_equal(oof['id'], train.id.to_numpy())
        assert np.array_equal(oof['s9'], s9_oof)
        assert np.array_equal(oof['blend'], np.where(firm_oof, s9_oof, .5*s9_oof + .5*oof['full']))
        blend_mae = float(np.abs(train.discount.to_numpy() - oof['blend']).mean())
        assert abs(blend_mae - 3.167287333409593) < 1e-12

    query = pd.read_csv(ROOT / test_source, usecols=lambda col: col not in {'n_messages', 'discount'})
    s9 = pd.read_csv(ROOT / reference, float_precision='round_trip')
    assert len(query) == 3000 and query.id.is_unique and query.id.notna().all()
    assert list(s9.columns) == ['id', 'discount'] and np.array_equal(query.id, s9.id)
    s9_pred = s9.discount.to_numpy(float)
    assert np.isfinite(s9_pred).all() and np.all((0 <= s9_pred) & (s9_pred <= 100))

    # Use the full-fit fold-1 seed convention already used for S9.
    fold = 1
    firm = query.price_firm.eq(1).to_numpy()
    if resume_archive:
        with np.load(artifact, allow_pickle=False) as prior:
            assert np.array_equal(prior['id'], query.id) and np.array_equal(prior['s9'], s9_pred)
            assert np.array_equal(prior['firm'], firm) and np.array_equal(prior['thresholds'], model.T)
            p42_pred, survival = prior['p42'], prior['survival']
            assert (len(survival) == len(query) and np.isfinite(survival).all()
                    and np.all((0 <= survival) & (survival <= 1)))
            assert np.max(np.diff(survival, axis=1)) < 1e-10
            assert np.array_equal(model.median(survival), p42_pred)
            archived_blend = prior['blend']
        diagnostics = {'recording': 'Fit passed its gradient checks before a manifest-only NameError.'}
    else:
        train_econ, query_econ = model.p36.economic(train, query, fold)
        x, v, y, xx, vv = model.prepare(train, query, train_econ, query_econ)
        p42_pred, survival, diagnostics = model.fit(x, v, y, xx, vv, True, start+300, check=True)
    blend = np.where(firm, s9_pred, .5*s9_pred + .5*p42_pred)
    assert np.isfinite(blend).all() and np.all((0 <= blend) & (blend <= 100))
    assert np.array_equal(blend[firm], s9_pred[firm]) and np.any(blend[~firm] != s9_pred[~firm])

    if resume_archive:
        assert np.array_equal(blend, archived_blend)
    else:
        with output.open('x', encoding='utf8', newline='') as csv:
            pd.DataFrame({'id': query.id, 'discount': blend}).to_csv(csv, index=False)
    checked = pd.read_csv(output, float_precision='round_trip')
    assert list(checked.columns) == ['id', 'discount']
    assert np.array_equal(checked.id, query.id) and np.array_equal(checked.discount, blend)
    if not resume_archive:
        np.savez_compressed(artifact, id=query.id.to_numpy(dtype=str), s9=s9_pred, p42=p42_pred,
                            firm=firm, blend=blend, thresholds=model.T, survival=survival)
    paths = [output, artifact, Path(__file__), ROOT/reference, ROOT/test_source,
             ROOT/'data/train.csv', OUT/'model.py', OUT/'manifest.json']
    save(manifest, dict(recipe='S9 on firm; 0.5 S9 + 0.5 P42 full on negotiable',
                        local_oof_mae=blend_mae, full_fit_fold_convention=fold, market_seed=220419,
                        ridge_seed=220456, train_rows=len(train), test_rows=len(query),
                        test_firm=int(firm.sum()), diagnostics=diagnostics,
                        seconds=time.perf_counter()-start, resumed_archive=resume_archive,
                        sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in paths}))
    print(f'Prepared {output.relative_to(ROOT)} with {len(checked)} checked predictions.')


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--resume-archive']):
        raise SystemExit('Usage: prepare_submission [--resume-archive]')
    main(resume_archive=bool(sys.argv[1:]))
