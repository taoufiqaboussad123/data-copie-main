"""Compare model families inside the non-fixed-price segment on identical folds."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

from kit.data import DATA, ROOT, TARGET
from kit.research_features import add_features, add_relative_price, HGB_PARAMS


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    records = []
    for seed in [42, 2025]:
        splits = list(KFold(5, shuffle=True, random_state=seed).split(train))
        preds = {name: np.full(len(y), np.nan) for name in ["HGB expert", "LightGBM MAE expert", "CatBoost MAE expert"]}
        times = {name: 0.0 for name in preds}
        for fold, (itr, iva) in enumerate(splits, 1):
            fit, val = train.iloc[itr], train.iloc[iva]
            firm_fit, firm_val = fit.price_firm.to_numpy() == 0, val.price_firm.to_numpy() == 0
            # Known fixed-price segment has a zero conditional median: use its MAE-optimal value.
            preds["HGB expert"][iva[~firm_val]] = 0.0
            preds["LightGBM MAE expert"][iva[~firm_val]] = 0.0
            preds["CatBoost MAE expert"][iva[~firm_val]] = 0.0
            xa = add_features(fit, ("age_price",))
            xb = add_features(val, ("age_price",))
            xa, xb = add_relative_price(fit, val, xa, xb)
            xa = xa.loc[firm_fit].reset_index(drop=True)
            xb = xb.loc[firm_val].reset_index(drop=True)
            yfit = y[itr][firm_fit]

            categories = list(xa.select_dtypes(include=["object", "string", "category"]).columns)
            levels = {}
            lgb_a, lgb_b = xa.copy(), xb.copy()
            for col in categories:
                lev = pd.Index(lgb_a[col].dropna().astype(str).unique())
                levels[col] = lev
                lgb_a[col] = pd.Categorical(lgb_a[col].astype("string"), categories=lev)
                val_col = lgb_b[col].astype("string")
                lgb_b[col] = pd.Categorical(val_col.where(val_col.isin(lev), pd.NA), categories=lev)

            start = time.perf_counter()
            lm = LGBMRegressor(objective="mae", num_leaves=15, n_estimators=650,
                               learning_rate=0.025, min_child_samples=60, reg_lambda=4,
                               verbosity=-1, n_jobs=4, random_state=seed)
            lm.fit(lgb_a, yfit, categorical_feature=categories)
            preds["LightGBM MAE expert"][iva[firm_val]] = np.maximum(0, lm.predict(lgb_b))
            times["LightGBM MAE expert"] += time.perf_counter() - start

            start = time.perf_counter()
            numeric = [c for c in xa.columns if c not in categories]
            prep = ColumnTransformer([
                ("num", SimpleImputer(strategy="median", add_indicator=True), numeric),
                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), categories),
            ], sparse_threshold=0)
            aa, bb = prep.fit_transform(xa), prep.transform(xb)
            cfg = dict(HGB_PARAMS); cfg["random_state"] = seed
            hgb = HistGradientBoostingRegressor(**cfg).fit(aa, yfit)
            preds["HGB expert"][iva[firm_val]] = np.maximum(0, hgb.predict(bb))
            times["HGB expert"] += time.perf_counter() - start

            start = time.perf_counter()
            ca, cb = xa.copy(), xb.copy()
            for col in categories:
                ca[col] = ca[col].fillna("__MISSING__").astype(str)
                cb[col] = cb[col].fillna("__MISSING__").astype(str)
            cat = CatBoostRegressor(loss_function="MAE", iterations=700, depth=6,
                                    learning_rate=0.04, l2_leaf_reg=5, verbose=False,
                                    thread_count=4, random_seed=seed, allow_writing_files=False)
            cat.fit(ca, yfit, cat_features=categories)
            preds["CatBoost MAE expert"][iva[firm_val]] = np.maximum(0, cat.predict(cb))
            times["CatBoost MAE expert"] += time.perf_counter() - start
            print(f"seed={seed} fold={fold} done", flush=True)
        for name, pred in preds.items():
            fold_mae = [mean_absolute_error(y[v], pred[v]) for _, v in splits]
            records.append({"seed": seed, "model": name, "oof_mae": float(mean_absolute_error(y, pred)),
                            "fold_mae": np.round(fold_mae, 4).tolist(),
                            "fold_std": float(np.std(fold_mae, ddof=1)), "seconds": round(times[name], 2)})
        print(pd.DataFrame(records).query("seed == @seed").sort_values("oof_mae").to_string(index=False), flush=True)
        (ROOT / "models" / "expert_algorithm_results_20261213.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("Saved models/expert_algorithm_results_20261213.json")


if __name__ == "__main__":
    main()
