"""Test non-fixed-price sub-experts by mileage, vehicle age and listing price."""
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


def transform(a, b):
    cat = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    num = [c for c in a.columns if c not in cat]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cat),
    ], sparse_threshold=0)
    return prep.fit_transform(a), prep.transform(b)


def segment_codes(fit: pd.DataFrame, val: pd.DataFrame, col: str, bins: int):
    train_values = pd.to_numeric(fit[col], errors="coerce")
    val_values = pd.to_numeric(val[col], errors="coerce")
    edges = np.unique(np.quantile(train_values.dropna(), np.linspace(0, 1, bins + 1)[1:-1]))
    codes_fit = pd.cut(train_values, [-np.inf, *edges, np.inf], labels=False, include_lowest=True)
    codes_val = pd.cut(val_values, [-np.inf, *edges, np.inf], labels=False, include_lowest=True)
    return codes_fit.fillna(-1).to_numpy(dtype=int), codes_val.fillna(-1).to_numpy(dtype=int)


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    configs = {"km_3": ("km", 3), "km_4": ("km", 4),
               "age_3": ("reg_year", 3), "age_4": ("reg_year", 4),
               "price_3": ("price_mad", 3), "price_4": ("price_mad", 4)}
    output = []
    for seed in [42, 2025, 2026]:
        folds = list(KFold(5, shuffle=True, random_state=seed).split(train))
        oof = {name: np.full(len(train), np.nan) for name in ["global"] + list(configs)}
        started = time.perf_counter()
        for fold, (itr, iva) in enumerate(folds, 1):
            fit, val = train.iloc[itr], train.iloc[iva]
            a = add_features(fit, ("age_price",)); b = add_features(val, ("age_price",))
            a, b = add_relative_price(fit, val, a, b)
            aa, bb = transform(a, b)
            fmask = fit.price_firm.to_numpy() == 0
            vmask = val.price_firm.to_numpy() == 0
            oof["global"][iva[~vmask]] = 0.0
            cfg = dict(HGB_PARAMS); cfg["random_state"] = seed
            base = HistGradientBoostingRegressor(**cfg).fit(aa[fmask], y[itr][fmask])
            oof["global"][iva[vmask]] = np.maximum(0, base.predict(bb[vmask]))
            for name, (col, n_bins) in configs.items():
                codes_fit, codes_val = segment_codes(fit.loc[fmask], val.loc[vmask], col, n_bins)
                local_pred = np.full(vmask.sum(), np.nan)
                for code in np.unique(codes_val):
                    vm = codes_val == code
                    fm = codes_fit == code
                    if fm.sum() < 150 or not vm.any():
                        local_pred[vm] = np.maximum(0, base.predict(bb[vmask][vm]))
                    else:
                        local_cfg = dict(cfg)
                        local_cfg["min_samples_leaf"] = min(35, max(15, int(fm.sum() * 0.03)))
                        model = HistGradientBoostingRegressor(**local_cfg).fit(aa[fmask][fm], y[itr][fmask][fm])
                        local_pred[vm] = np.maximum(0, model.predict(bb[vmask][vm]))
                oof[name][iva[~vmask]] = 0.0
                oof[name][iva[vmask]] = local_pred
            print(f"seed={seed} fold={fold} finished", flush=True)
        rows = []
        for name, pred in oof.items():
            fmae = [mean_absolute_error(y[v], pred[v]) for _, v in folds]
            rows.append({"model": name, "oof_mae": float(mean_absolute_error(y, pred)),
                         "fold_mae": np.round(fmae, 4).tolist(), "fold_std": float(np.std(fmae, ddof=1))})
        result = {"seed": seed, "results": sorted(rows, key=lambda r: r["oof_mae"]),
                  "seconds": round(time.perf_counter() - started, 2)}
        output.append(result)
        print(json.dumps(result, indent=2), flush=True)
        (ROOT / "models" / "negotiable_segment_results_20261213.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Saved models/negotiable_segment_results_20261213.json")


if __name__ == "__main__":
    main()
