"""Extra validation for price-firm experts on unseen sellers and a new seed."""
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
from kit.research_features import add_features, add_relative_price, HGB_PARAMS


def make_matrices(a, b):
    cat = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    num = [c for c in a.columns if c not in cat]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cat),
    ], sparse_threshold=0)
    return prep.fit_transform(a), prep.transform(b)


def score_splits(train, y, splits, label):
    pred_global = np.full(len(y), np.nan)
    pred_firm = np.full(len(y), np.nan)
    fold_details = []
    started = time.perf_counter()
    for f, (itr, iva) in enumerate(splits, 1):
        fit, val = train.iloc[itr], train.iloc[iva]
        a, b = add_features(fit, ("age_price",)), add_features(val, ("age_price",))
        a, b = add_relative_price(fit, val, a, b)
        aa, bb = make_matrices(a, b)
        cfg = dict(HGB_PARAMS); cfg["random_state"] = 2026
        base = HistGradientBoostingRegressor(**cfg).fit(aa, y[itr])
        pred_global[iva] = np.maximum(0, base.predict(bb))
        expert = np.full(len(iva), np.nan)
        for firm in [0, 1]:
            mask_fit = fit.price_firm.to_numpy() == firm
            mask_val = val.price_firm.to_numpy() == firm
            cfg_local = dict(cfg); cfg_local["min_samples_leaf"] = 35 if mask_fit.sum() < 800 else 25
            model = HistGradientBoostingRegressor(**cfg_local).fit(aa[mask_fit], y[itr][mask_fit])
            expert[mask_val] = np.maximum(0, model.predict(bb[mask_val]))
        pred_firm[iva] = expert
        fold_details.append({"fold": f, "n": len(iva), "global_mae": float(mean_absolute_error(y[iva], pred_global[iva])),
                             "by_firm_mae": float(mean_absolute_error(y[iva], pred_firm[iva])),
                             "global_mae_firm0": float(mean_absolute_error(y[iva][val.price_firm.to_numpy()==0], pred_global[iva][val.price_firm.to_numpy()==0])),
                             "expert_mae_firm0": float(mean_absolute_error(y[iva][val.price_firm.to_numpy()==0], pred_firm[iva][val.price_firm.to_numpy()==0])),
                             "global_mae_firm1": float(mean_absolute_error(y[iva][val.price_firm.to_numpy()==1], pred_global[iva][val.price_firm.to_numpy()==1])),
                             "expert_mae_firm1": float(mean_absolute_error(y[iva][val.price_firm.to_numpy()==1], pred_firm[iva][val.price_firm.to_numpy()==1]))})
        print(f"{label} fold={f}: global={fold_details[-1]['global_mae']:.4f}; expert={fold_details[-1]['by_firm_mae']:.4f}", flush=True)
    f_global = [r["global_mae"] for r in fold_details]
    f_expert = [r["by_firm_mae"] for r in fold_details]
    return {"validation": label, "folds": fold_details,
            "global_oof_mae": float(mean_absolute_error(y, pred_global)),
            "by_firm_oof_mae": float(mean_absolute_error(y, pred_firm)),
            "global_fold_mean": float(np.mean(f_global)), "global_fold_sd": float(np.std(f_global, ddof=1)),
            "expert_fold_mean": float(np.mean(f_expert)), "expert_fold_sd": float(np.std(f_expert, ddof=1)),
            "seconds": round(time.perf_counter() - started, 2)}


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    kfold = list(KFold(5, shuffle=True, random_state=2026).split(train))
    group = list(GroupKFold(5).split(train, y, groups=train.seller_id))
    results = [score_splits(train, y, kfold, "KFold seed 2026"),
               score_splits(train, y, group, "GroupKFold by seller_id")]
    out = ROOT / "models" / "specialist_confirmation_20261212.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
