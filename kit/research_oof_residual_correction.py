"""Leakage-safe OOF residual corrections for the market-gap HGB candidate."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder

from kit.data import DATA, ROOT, TARGET
from kit.research_advanced_candidates import add_gap_interactions, price_gap_fold, hgb_fit
from kit.research_features import HGB_PARAMS
from kit.research_four_hypotheses import protocol_result, splits_for

PROTOCOLS = [("KFold_42", 42, False), ("KFold_2025", 2025, False), ("GroupKFold_seller", 2026, True)]


def preprocess(a, b):
    cats = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in a.columns if c not in cats]
    tr = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    return tr.fit_transform(a), tr.transform(b)


def fit_predict(a, b, xfit, val, yfit, seed):
    return hgb_fit(a, b, xfit, val, yfit, seed, "percentage")


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(float)
    output = []
    for name, seed, grouped in PROTOCOLS:
        splits = splits_for(train, seed, grouped)
        preds = {k: np.full(len(train), np.nan) for k in ["base", "base_plus_oof_median", "base_plus_oof_hgb"]}
        start = time.perf_counter()
        for fold, (itr, iva) in enumerate(splits, 1):
            fit, val = train.iloc[itr], train.iloc[iva]
            xfit, xval, _, _ = price_gap_fold(fit, val, seed + fold * 100, grouped)
            aa, bb = preprocess(xfit, xval)
            # OOF residuals are generated only inside outer training rows.
            sub_idx = np.flatnonzero(fit.price_firm.to_numpy() == 0)
            inner = (list(GroupKFold(3).split(sub_idx, groups=fit.iloc[sub_idx].seller_id)) if grouped
                     else list(KFold(3, shuffle=True, random_state=seed + 707 + fold).split(sub_idx)))
            oof = np.full(len(fit), np.nan)
            for j, (ia, ib) in enumerate(inner):
                tr_idx, ho_idx = sub_idx[ia], sub_idx[ib]
                cfg = dict(HGB_PARAMS); cfg["random_state"] = seed + fold * 1000 + j
                m = HistGradientBoostingRegressor(**cfg).fit(aa[tr_idx], y[itr][tr_idx])
                oof[ho_idx] = np.maximum(0, m.predict(aa[ho_idx]))
            outer = fit_predict(aa, bb, xfit, val, y[itr], seed + fold)
            rows = np.flatnonzero(np.isfinite(oof))
            residual = y[itr][rows] - oof[rows]
            val_mask = val.price_firm.to_numpy() == 0
            preds["base"][iva] = outer

            # Constant median correction, estimated from genuine inner OOF residuals.
            correction = float(np.median(residual))
            adjusted = outer.copy()
            adjusted[val_mask] = np.maximum(0, adjusted[val_mask] + correction)
            preds["base_plus_oof_median"][iva] = adjusted

            # Shallow median residual learner; only OOF residual targets are used.
            cols = [c for c in ["market_log_price_gap_oof", "vehicle_age", "log_km", "price_mad", "reg_year", "km"] if c in xfit]
            train_meta = xfit.iloc[rows][cols].copy()
            val_meta = xval[cols].copy()
            train_meta["base_oof_prediction"] = oof[rows]
            val_meta["base_oof_prediction"] = outer
            meta = HistGradientBoostingRegressor(loss="quantile", quantile=0.5,
                max_iter=120, max_leaf_nodes=7, min_samples_leaf=45, learning_rate=0.04,
                l2_regularization=8, early_stopping=False, random_state=seed + fold)
            meta.fit(train_meta, residual)
            adjusted_meta = outer.copy()
            adjusted_meta[val_mask] = np.maximum(0, outer[val_mask] + meta.predict(val_meta.loc[val_mask]))
            preds["base_plus_oof_hgb"][iva] = adjusted_meta
            print(f"{name}: residual correction fold {fold}/5 complete", flush=True)
        metrics = {key: protocol_result(name, y, pred, splits) for key, pred in preds.items()}
        output.append({"protocol": name, "models": metrics, "seconds": round(time.perf_counter() - start, 2)})
        path = ROOT / "models" / "oof_residual_correction_results_20261213.json"
        path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(json.dumps(output[-1], indent=2), flush=True)
    print("Saved models/oof_residual_correction_results_20261213.json")


if __name__ == "__main__":
    main()
