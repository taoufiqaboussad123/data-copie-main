"""Ablate richer feature families inside the validated price-firm experts."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

from kit.data import DATA, ROOT, TARGET
from kit.research_features import add_features, add_relative_price, HGB_PARAMS

FEATURES = {
    "age_usage": ("age_price",),
    "age_usage_seller": ("age_price", "seller", "firm"),
    "age_usage_text_options": ("age_price", "text", "options"),
    "age_usage_time_geo": ("age_price", "time_geo"),
    "all_structured": ("age_price", "seller", "firm", "text", "options", "time_geo", "missing"),
}


def transform(a, b):
    cats = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in a.columns if c not in cats]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    return prep.fit_transform(a), prep.transform(b)


def evaluate(train, y, seed):
    folds = list(KFold(5, shuffle=True, random_state=seed).split(train))
    predictions = {name: np.full(len(train), np.nan) for name in FEATURES}
    times = {name: 0.0 for name in FEATURES}
    for fold, (itr, iva) in enumerate(folds, 1):
        fit, val = train.iloc[itr], train.iloc[iva]
        for name, families in FEATURES.items():
            started = time.perf_counter()
            a, b = add_features(fit, families), add_features(val, families)
            a, b = add_relative_price(fit, val, a, b)
            aa, bb = transform(a, b)
            pred = np.full(len(iva), np.nan)
            for firm in [0, 1]:
                mask_a, mask_b = fit.price_firm.to_numpy() == firm, val.price_firm.to_numpy() == firm
                cfg = dict(HGB_PARAMS); cfg["random_state"] = seed
                cfg["min_samples_leaf"] = 35 if mask_a.sum() < 800 else 25
                model = HistGradientBoostingRegressor(**cfg).fit(aa[mask_a], y[itr][mask_a])
                pred[mask_b] = np.maximum(0, model.predict(bb[mask_b]))
            predictions[name][iva] = pred
            times[name] += time.perf_counter() - started
        print(f"seed={seed} fold={fold} all feature variants done", flush=True)
    rows = []
    for name, pred in predictions.items():
        fold_mae = [mean_absolute_error(y[v], pred[v]) for _, v in folds]
        by_firm = {}
        for firm in [0, 1]:
            mask = train.price_firm.to_numpy() == firm
            by_firm[str(firm)] = {"n": int(mask.sum()), "mae": float(mean_absolute_error(y[mask], pred[mask]))}
        rows.append({"model": name, "mae": float(mean_absolute_error(y, pred)),
                     "fold_mae": np.round(fold_mae, 4).tolist(), "fold_std": float(np.std(fold_mae, ddof=1)),
                     "by_price_firm": by_firm, "seconds": round(times[name], 2)})
    return {"seed": seed, "results": sorted(rows, key=lambda r: r["mae"])}


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    results = [evaluate(train, y, seed) for seed in [42, 2025]]
    out = ROOT / "models" / "expert_feature_results_20261213.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
