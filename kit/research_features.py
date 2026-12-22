"""Reproducible, leakage-safe feature research for the vehicle-discount challenge.

No external data is read. All target encodings and price references are built
inside the training portion of each outer fold. Run from the repository root:
    .venv-windows/Scripts/python.exe -m kit.research_features
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

from kit.data import DATA, ROOT, TARGET

FAMILIES = {
    "age_usage": ["age_price"],
    "seller_deal": ["seller", "firm"],
    "ad_text_options": ["text", "options"],
    "time_geo": ["time_geo"],
    "all_structured": ["age_price", "seller", "firm", "text", "options", "time_geo", "missing"],
}
HGB_PARAMS = dict(loss="quantile", quantile=0.5, max_iter=300, max_leaf_nodes=15,
                  learning_rate=0.08, l2_regularization=3, min_samples_leaf=25,
                  early_stopping=False, random_state=42)


def source_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["id", TARGET, "n_messages"], errors="ignore").copy()


def add_features(df: pd.DataFrame, families: tuple[str, ...] = ()) -> pd.DataFrame:
    src = source_features(df)
    missing = src.isna()
    x = src.copy()
    age = (2026 - x.reg_year).clip(lower=0)
    if "age_price" in families:
        x["vehicle_age"] = age
        x["log_price"] = np.log1p(x.price_mad.clip(lower=0))
        x["log_km"] = np.log1p(x.km.clip(lower=0))
        x["km_per_year"] = x.km / age.clip(lower=1)
        x["price_per_engine_l"] = x.price_mad / x.engine_l.replace(0, np.nan)
        x["price_per_fiscal_power"] = x.price_mad / x.fiscal_power.replace(0, np.nan)
        x["age_x_log_km"] = age * x.log_km
        x["age_x_log_price"] = age * x.log_price
        x["km_x_price"] = x.log_km * x.log_price
    if "seller" in families:
        x["seller_city"] = x.seller_type.fillna("__NA__").astype(str) + "|" + x.city.fillna("__NA__").astype(str)
        x["seller_firm"] = x.seller_type.fillna("__NA__").astype(str) + "|" + x.price_firm.astype(str)
        x["seller_type_x_n_ads"] = x.seller_n_ads * (x.seller_type == "professional").astype(int)
        x["verified_x_professional"] = x.phone_verified * (x.seller_type == "professional").astype(int)
        x["seller_tenure_per_ads"] = x.seller_since_months / x.seller_n_ads.clip(lower=1)
    if "firm" in families:
        x["firm_private"] = x.price_firm * (x.seller_type == "private").astype("int8")
        x["firm_professional"] = x.price_firm * (x.seller_type == "professional").astype("int8")
        x["firm_log_price"] = x.price_firm * np.log1p(x.price_mad.clip(lower=0))
    if "text" in families:
        v = x.version.fillna("").astype(str).str.lower()
        x["version_token_count"] = v.str.split().str.len()
        x["version_char_count"] = v.str.len()
        for token in ["diesel", "essence", "turbo", "hybrid", "4x4", "sport", "luxe", "dci", "tdi", "hdi", "tsi", "automatique", "confort"]:
            x["version_" + token] = v.str.contains(token, regex=False).astype("int8")
    if "options" in families:
        opt_cols = [c for c in x.columns if c.startswith("opt_")]
        x["option_count"] = x[opt_cols].fillna(0).sum(axis=1)
        x["option_fraction"] = x["option_count"] / max(1, len(opt_cols))
        x["has_safety_options"] = x[[c for c in opt_cols if any(k in c for k in ["airbags", "abs", "esp", "radar", "camera"]) ]].fillna(0).sum(axis=1)
        x["photos_per_title_char"] = x.n_photos / x.title_length.clip(lower=1)
        x["description_per_title"] = x.desc_length / x.title_length.clip(lower=1)
        x["owner_vehicle_age"] = x.first_owner * age
    if "time_geo" in families:
        # Cyclic encodings respect that hour 23 is close to hour 0.
        for col, period in [("ad_hour", 24), ("ad_weekday", 7), ("post_month", 12)]:
            x[f"{col}_sin"] = np.sin(2 * np.pi * x[col] / period)
            x[f"{col}_cos"] = np.cos(2 * np.pi * x[col] / period)
        x["lat_lon"] = x.lat * x.lon
        x["geo_lat_sq"] = x.lat ** 2
        x["geo_lon_sq"] = x.lon ** 2
        x["month_x_firm"] = x.post_month * x.price_firm
    if "missing" in families:
        x["missing_count"] = missing.sum(axis=1)
        for col in missing.columns:
            x[col + "_missing"] = missing[col].astype("int8")
    return x


def add_relative_price(train_part: pd.DataFrame, apply_part: pd.DataFrame,
                       xfit: pd.DataFrame, xapply: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    logp = np.log1p(train_part.price_mad.clip(lower=0).to_numpy(dtype=float))
    prior = float(logp.mean())
    for cols, label in [(["make", "model"], "model"),
                        (["make", "model", "reg_year"], "model_year")]:
        kfit = train_part[cols].fillna("__NA__").astype(str).agg("|".join, axis=1)
        kapp = apply_part[cols].fillna("__NA__").astype(str).agg("|".join, axis=1)
        stats = pd.DataFrame({"k": kfit.to_numpy(), "v": logp}).groupby("k").v.agg(["sum", "count"])
        sums = stats["sum"].reindex(kfit).to_numpy()
        counts = stats["count"].reindex(kfit).to_numpy()
        loo = np.full(len(logp), prior)
        mask = counts > 1
        loo[mask] = (sums[mask] - logp[mask]) / (counts[mask] - 1)
        means = stats["sum"] / stats["count"]
        xfit[f"ref_logprice_{label}"] = loo
        xapply[f"ref_logprice_{label}"] = kapp.map(means).fillna(prior).to_numpy()
    xfit["price_vs_model"] = logp - xfit.ref_logprice_model.to_numpy()
    xapply["price_vs_model"] = np.log1p(apply_part.price_mad.clip(lower=0).to_numpy()) - xapply.ref_logprice_model.to_numpy()
    return xfit, xapply


def key_features(df: pd.DataFrame) -> pd.DataFrame:
    k = pd.DataFrame(index=df.index)
    def join(cols: list[str]) -> pd.Series:
        return df[cols].fillna("__NA__").astype(str).agg("|".join, axis=1)
    for name, cols in {
        "te_seller": ["seller_id"],
        "te_make_model": ["make", "model"],
        "te_model_year": ["make", "model", "reg_year"],
        "te_seller_model": ["seller_id", "make", "model"],
        "te_make_model_city": ["make", "model", "city"],
        "te_seller_city": ["seller_id", "city"],
        "te_seller_type": ["seller_type"],
        "te_city": ["city"],
        "te_fuel_make_model": ["make", "model", "fuel"],
    }.items():
        k[name] = join(cols)
    return k


def add_crossfit_target_means(train_part: pd.DataFrame, apply_part: pd.DataFrame,
                              y_fit: np.ndarray, alpha: float = 10.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Smoothed mean encodings; train rows exclude their own target exactly."""
    a, b = pd.DataFrame(index=train_part.index), pd.DataFrame(index=apply_part.index)
    ka, kb = key_features(train_part), key_features(apply_part)
    target_sum = float(np.sum(y_fit))
    for col in ka:
        frame = pd.DataFrame({"key": ka[col].to_numpy(), "target": y_fit})
        stats = frame.groupby("key").target.agg(["sum", "count"])
        counts = stats["count"].reindex(ka[col]).to_numpy(dtype=float)
        sums = stats["sum"].reindex(ka[col]).to_numpy(dtype=float)
        # Leave each row out of both its category statistic and the global prior.
        row_prior = (target_sum - y_fit) / max(1, len(y_fit) - 1)
        train_enc = (sums - y_fit + alpha * row_prior) / (counts - 1 + alpha)
        prior = target_sum / len(y_fit)
        mapping = (stats["sum"] + alpha * prior) / (stats["count"] + alpha)
        a[col] = train_enc
        b[col] = kb[col].map(mapping).fillna(prior).to_numpy(dtype=float)
    return a, b


def dense_matrices(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cats = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in a.columns if c not in cats]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    return prep.fit_transform(a), prep.transform(b)


def evaluate(train: pd.DataFrame, y: np.ndarray, seed: int,
             candidates: list[tuple[str, tuple[str, ...], bool, str]]) -> list[dict]:
    splits = list(KFold(5, shuffle=True, random_state=seed).split(train))
    predictions = {name: np.full(len(train), np.nan) for name, *_ in candidates}
    timings = {name: 0.0 for name, *_ in candidates}
    for fold_number, (fit_idx, val_idx) in enumerate(splits, 1):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        for name, fam, use_te, model_kind in candidates:
            started = time.perf_counter()
            xa = add_features(fit, fam)
            xb = add_features(val, fam)
            xa, xb = add_relative_price(fit, val, xa, xb)
            if use_te:
                ta, tb = add_crossfit_target_means(fit, val, y[fit_idx], alpha=10)
                xa = pd.concat([xa.reset_index(drop=True), ta.reset_index(drop=True)], axis=1)
                xb = pd.concat([xb.reset_index(drop=True), tb.reset_index(drop=True)], axis=1)
            if model_kind == "hgb":
                ma, mb = dense_matrices(xa, xb)
                model = HistGradientBoostingRegressor(**HGB_PARAMS)
                model.fit(ma, y[fit_idx])
                pred = model.predict(mb)
            else:
                # LightGBM uses fold-fitted category vocabularies without a global encoder.
                cats = list(xa.select_dtypes(include=["object", "string", "category"]).columns)
                for col in cats:
                    levels = pd.Index(xa[col].dropna().astype(str).unique())
                    xa[col] = pd.Categorical(xa[col].astype("string"), categories=levels)
                    vals = xb[col].astype("string")
                    xb[col] = pd.Categorical(vals.where(vals.isin(levels), pd.NA), categories=levels)
                model = LGBMRegressor(objective="mae", num_leaves=15, n_estimators=650,
                                      learning_rate=0.025, min_child_samples=60,
                                      reg_lambda=4, verbosity=-1, n_jobs=4, random_state=seed)
                model.fit(xa, y[fit_idx], categorical_feature=cats)
                pred = model.predict(xb)
            timings[name] += time.perf_counter() - started
            print(f"seed={seed} fold={fold_number} candidate={name} completed", flush=True)
            predictions[name][val_idx] = np.maximum(0, pred)
    rows = []
    for name, *_ in candidates:
        fold_mae = [mean_absolute_error(y[v], predictions[name][v]) for _, v in splits]
        rows.append({"seed": seed, "model": name, "fold_mae": np.round(fold_mae, 4).tolist(),
                     "mae_mean": float(np.mean(fold_mae)), "mae_std": float(np.std(fold_mae, ddof=1)),
                     "seconds": round(timings[name], 2)})
    return rows


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    candidates = [
        ("HGB relative-price baseline", (), False, "hgb"),
        ("HGB + age and usage", tuple(FAMILIES["age_usage"]), False, "hgb"),
        ("HGB + seller and deal interactions", tuple(FAMILIES["seller_deal"]), False, "hgb"),
        ("HGB + text and equipment summaries", tuple(FAMILIES["ad_text_options"]), False, "hgb"),
        ("HGB + cyclic time and geo", tuple(FAMILIES["time_geo"]), False, "hgb"),
        ("HGB + all structured features", tuple(FAMILIES["all_structured"]), False, "hgb"),
        ("HGB + crossfit target means", (), True, "hgb"),
        ("HGB + all structured + crossfit target means", tuple(FAMILIES["all_structured"]), True, "hgb"),
        ("LightGBM + all structured + crossfit target means", tuple(FAMILIES["all_structured"]), True, "lgb"),
    ]
    records = []
    for seed in [42, 2025]:
        print(f"Starting five-fold experiment, seed={seed}", flush=True)
        records.extend(evaluate(train, y, seed, candidates))
        print(pd.DataFrame(records).query("seed == @seed").sort_values("mae_mean").to_string(index=False), flush=True)
        out = ROOT / "models" / "feature_research_results_20261212.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"Saved results so far: {out.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
