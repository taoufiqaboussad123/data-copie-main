"""Test leakage-safe prediction corrections from peer vehicle/seller groups."""
from __future__ import annotations

import json
import time
from pathlib import Path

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


def make_keys(df: pd.DataFrame) -> dict[str, pd.Series]:
    def cat(cols):
        return df[cols].fillna("__NA__").astype(str).agg("|".join, axis=1)
    return {
        "seller_id": cat(["seller_id"]),
        "make_model": cat(["make", "model"]),
        "make_model_year": cat(["make", "model", "reg_year"]),
        "make_model_year_fuel": cat(["make", "model", "reg_year", "fuel"]),
        "make_model_year_seller": cat(["make", "model", "reg_year", "seller_type"]),
        "model_year_city": cat(["model", "reg_year", "city"]),
        "make_model_firm_city": cat(["make", "model", "price_firm", "city"]),
    }


def prep(a: pd.DataFrame, b: pd.DataFrame):
    cats = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in a.columns if c not in cats]
    t = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    return t.fit_transform(a), t.transform(b)


def evaluate(train: pd.DataFrame, y: np.ndarray, seed: int) -> dict:
    base = np.full(len(y), np.nan)
    group_pred = {f"{name}_a{alpha}": np.full(len(y), np.nan)
                  for name in make_keys(train) for alpha in [2, 5, 10]}
    backoff = np.full(len(y), np.nan)
    splits = list(KFold(5, shuffle=True, random_state=seed).split(train))
    start = time.perf_counter()
    for fold, (itr, iva) in enumerate(splits, 1):
        fit, val = train.iloc[itr], train.iloc[iva]
        xa, xb = add_features(fit, ("age_price",)), add_features(val, ("age_price",))
        xa, xb = add_relative_price(fit, val, xa, xb)
        aa, bb = prep(xa, xb)
        cfg = dict(HGB_PARAMS)
        cfg["random_state"] = seed
        model = HistGradientBoostingRegressor(**cfg).fit(aa, y[itr])
        base[iva] = np.maximum(0, model.predict(bb))
        keys_fit, keys_val = make_keys(fit), make_keys(val)
        prior = float(np.median(y[itr]))
        for name in make_keys(train):
            stats = pd.DataFrame({"key": keys_fit[name].to_numpy(), "target": y[itr]}).groupby("key").target.agg(["median", "count"])
            for alpha in [2, 5, 10]:
                mapped = keys_val[name].map(stats["median"])
                counts = keys_val[name].map(stats["count"]).fillna(0).to_numpy(dtype=float)
                vals = mapped.fillna(prior).to_numpy(dtype=float)
                shrunk = (counts / (counts + alpha)) * vals + (alpha / (counts + alpha)) * prior
                group_pred[f"{name}_a{alpha}"][iva] = shrunk
        # Hierarchical median backoff; only use a group once it has enough examples.
        chosen = np.full(len(iva), prior)
        chosen_count = np.zeros(len(iva))
        for name, min_n in [("seller_id", 8), ("make_model", 8), ("make_model_year", 5),
                            ("make_model_year_fuel", 4), ("make_model_year_seller", 5)]:
            stats = pd.DataFrame({"key": keys_fit[name].to_numpy(), "target": y[itr]}).groupby("key").target.agg(["median", "count"])
            counts = keys_val[name].map(stats["count"]).fillna(0).to_numpy(dtype=float)
            medians = keys_val[name].map(stats["median"]).fillna(prior).to_numpy(dtype=float)
            use = counts >= min_n
            chosen[use] = medians[use]
            chosen_count[use] = counts[use]
        backoff[iva] = chosen
        print(f"seed={seed} fold={fold} finished", flush=True)
    results = {"seed": seed, "base_hgb_age_usage_mae": float(mean_absolute_error(y, base)),
               "base_hgb_age_usage_fold_mae": [round(mean_absolute_error(y[v], base[v]), 4) for _, v in splits],
               "fold_std": float(np.std([mean_absolute_error(y[v], base[v]) for _, v in splits], ddof=1)),
               "seconds": round(time.perf_counter() - start, 2)}
    groups = []
    for name, pred in group_pred.items():
        groups.append({"peer": name, "mae": float(mean_absolute_error(y, pred)),
                       "fold_mae": [round(mean_absolute_error(y[v], pred[v]), 4) for _, v in splits]})
    results["peer_group_only"] = sorted(groups, key=lambda z: z["mae"])
    blends = []
    for name, pred in group_pred.items():
        for weight in [0.1, 0.2, 0.35, 0.5]:
            combo = (1 - weight) * base + weight * pred
            fold_mae = [mean_absolute_error(y[v], combo[v]) for _, v in splits]
            blends.append({"peer": name, "weight": weight, "mae": float(mean_absolute_error(y, combo)),
                           "fold_mae": np.round(fold_mae, 4).tolist(), "fold_std": float(np.std(fold_mae, ddof=1))})
    for weight in [0.1, 0.2, 0.35, 0.5]:
        combo = (1 - weight) * base + weight * backoff
        fold_mae = [mean_absolute_error(y[v], combo[v]) for _, v in splits]
        blends.append({"peer": "hierarchical_backoff", "weight": weight, "mae": float(mean_absolute_error(y, combo)),
                       "fold_mae": np.round(fold_mae, 4).tolist(), "fold_std": float(np.std(fold_mae, ddof=1))})
    results["best_blends"] = sorted(blends, key=lambda z: z["mae"])[:10]
    results["hierarchical_group_only_mae"] = float(mean_absolute_error(y, backoff))
    return results


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    results = [evaluate(train, y, seed) for seed in [42, 2025]]
    path = ROOT / "models" / "peer_prediction_results_20261212.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for result in results:
        print(json.dumps({k: v for k, v in result.items() if k != "peer_group_only"}, indent=2))
        print("best group-only", result["peer_group_only"][:5])
    print(f"Saved: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
