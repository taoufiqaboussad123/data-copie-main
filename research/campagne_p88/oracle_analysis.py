"""Oracle diagnostics for a curated, fully OOF-aligned CSV matrix.

Input contract: one row per train observation; required columns row_id,target,fold,
pred__MODEL (one per model), and optional segment__NAME binary columns.
All predictions must be generated without training on their row's target.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    d = pd.read_csv(args.input)
    required = {'row_id', 'target', 'fold'}
    if missing := required - set(d.columns):
        raise SystemExit(f'Missing required columns: {sorted(missing)}')
    pred_cols = [c for c in d.columns if c.startswith('pred__')]
    seg_cols = [c for c in d.columns if c.startswith('segment__')]
    if len(pred_cols) < 2:
        raise SystemExit('Need at least two complete OOF prediction columns pred__MODEL.')
    if d.row_id.isna().any() or d.row_id.duplicated().any():
        raise SystemExit('row_id must be nonmissing and unique: exactly one row per observation.')
    numeric = d[['target', *pred_cols]].apply(pd.to_numeric, errors='coerce')
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise SystemExit('Targets and every model prediction must be finite and complete.')
    if d.fold.isna().any():
        raise SystemExit('fold must be present for every row.')
    y = numeric.target.to_numpy(float)
    P = numeric[pred_cols].to_numpy(float)
    E = y[:, None] - P
    ae = np.abs(E)
    n, m = P.shape
    names = [c.removeprefix('pred__') for c in pred_cols]
    maes = ae.mean(axis=0)
    global_best = int(np.argmin(maes))
    # Convex MAE blend via linear programming: variables w(m), u(n),
    # minimize sum(u)/n subject to +/- (P w - y) <= u, w>=0, sum(w)=1.
    c = np.r_[np.zeros(m), np.ones(n) / n]
    Ps = csr_matrix(P)
    In = eye(n, format='csr')
    A1 = hstack([Ps, -In], format='csr')
    A2 = hstack([-Ps, -In], format='csr')
    b1, b2 = y, -y
    Aeq = csr_matrix((np.ones(m), (np.zeros(m), np.arange(m))), shape=(1, m+n))
    bounds = [(0, 1)]*m + [(0, None)]*n
    opt = linprog(c, A_ub=vstack([A1, A2], format="csr"), b_ub=np.r_[b1, b2],
                  A_eq=Aeq, b_eq=[1], bounds=bounds, method='highs')
    if not opt.success:
        raise SystemExit(f'Convex MAE optimization failed: {opt.message}')
    w = opt.x[:m]
    blend = P @ w
    best_i = ae.argmin(axis=1)
    oracle_obs = ae[np.arange(n), best_i]
    # Per-segment expert oracle and contribution of each segment to total abs error.
    seg_results = {}
    for col in seg_cols:
        mask = d[col].fillna(False).astype(bool).to_numpy()
        if not mask.any():
            continue
        seg_mae = ae[mask].mean(axis=0)
        fixed_best = int(np.argmin(seg_mae))
        abs_sum_by_model = ae[mask].sum(axis=0)
        abs_share_by_model = abs_sum_by_model / ae.sum(axis=0)
        counts = np.bincount(best_i[mask], minlength=m)
        seg_results[col.removeprefix('segment__')] = {
            'n': int(mask.sum()), 'population_fraction': float(mask.mean()),
            'reference_model': names[global_best],
            'abs_error_sum': float(abs_sum_by_model[global_best]),
            'abs_error_share': float(abs_share_by_model[global_best]),
            'abs_error_sum_by_model': dict(zip(names, map(float, abs_sum_by_model))),
            'abs_error_share_by_model': dict(zip(names, map(float, abs_share_by_model))),
            'mae_by_model': dict(zip(names, map(float, seg_mae))),
            'best_fixed_expert_by_segment': names[fixed_best],
            'best_fixed_expert_segment_mae': float(seg_mae[fixed_best]),
            'best_expert_oracle_mae': float(oracle_obs[mask].mean()),
            'oracle_selected_expert_counts': dict(zip(names, map(int, counts))),
        }
    rows = pd.DataFrame({'row_id': d.row_id, 'target': y, 'fold': d.fold})
    for j, name in enumerate(names):
        rows[f'pred__{name}'] = P[:, j]
        rows[f'abs_error__{name}'] = ae[:, j]
    rows['oracle_best_expert'] = [names[k] for k in best_i]
    rows['oracle_best_abs_error'] = oracle_obs
    rows['optimized_global_blend'] = blend
    rows['optimized_global_blend_abs_error'] = np.abs(y-blend)
    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out/'per_observation.csv', index=False)
    corr = pd.DataFrame(E, columns=names).corr(method='pearson')
    corr.to_csv(args.out/'residual_correlation.csv')
    summary = {
        'n': n, 'folds': {str(k): int(v) for k, v in d.fold.value_counts().sort_index().items()},
        'fold_mae': {str(k): dict(zip(names, map(float, ae[d.fold.eq(k).to_numpy()].mean(axis=0)))) for k in sorted(d.fold.unique())},
        'models': dict(zip(names, map(float, maes))),
        'residual_correlation_pearson': corr.to_dict(),
        'oracle_best_expert_by_observation': {
            'mae': float(oracle_obs.mean()),
            'unattainable_diagnostic_only': True,
            'selected_expert_counts': dict(zip(names, map(int, np.bincount(best_i, minlength=m)))),
        },
        'oracle_best_expert_per_segment': seg_results,
        'global_convex_mae_blend': {
            'mae_in_same_data_optimistic_not_oof': float(np.abs(y-blend).mean()),
            'weights': dict(zip(names, map(float, w))),
            'warning': 'Weights are fit and scored on this same OOF matrix; this is diagnostic only. Learn weights inside outer training folds for predictive estimates.',
        },
        'potential_gain_vs_best_single_expert': float(maes.min()-oracle_obs.mean()),
        'complementarity_summary': {
            'mean_pairwise_residual_correlation': float(corr.to_numpy()[np.triu_indices(m, 1)].mean()),
            'oracle_gain_vs_best_single': float(maes.min()-oracle_obs.mean()),
        },
        'segments': seg_results,
    }
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()


