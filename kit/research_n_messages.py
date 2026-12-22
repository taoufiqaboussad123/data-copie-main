"""Error analysis and strict cross-fitted n_messages proxy experiment.

No actual n_messages value is ever used as a predictor. Each training row gets
an auxiliary prediction from a model that did not train on that row's count.
Outer validation and test rows use only auxiliary-model predictions.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder

from kit.data import DATA, ROOT, TARGET
from kit.research_features import add_features, add_relative_price, HGB_PARAMS


def message_features(df: pd.DataFrame) -> pd.DataFrame:
    # Remove the count, ID and primary target. No missingness flag for the count.
    return df.drop(columns=["id", TARGET, "n_messages"], errors="ignore").copy()


def fit_message_model(fit: pd.DataFrame, apply: pd.DataFrame, seed: int):
    xfit, xapply = message_features(fit), message_features(apply)
    cats = list(xfit.select_dtypes(include=["object", "string", "category"]).columns)
    for col in cats:
        levels = pd.Index(xfit[col].dropna().astype(str).unique())
        xfit[col] = pd.Categorical(xfit[col].astype("string"), categories=levels)
        values = xapply[col].astype("string")
        xapply[col] = pd.Categorical(values.where(values.isin(levels), pd.NA), categories=levels)
    observed = fit.n_messages.notna().to_numpy()
    model = LGBMRegressor(objective="regression_l1", num_leaves=15, n_estimators=300,
                          learning_rate=0.03, min_child_samples=30, reg_lambda=4,
                          verbosity=-1, n_jobs=4, random_state=seed)
    model.fit(xfit.loc[observed], np.log1p(fit.loc[observed, "n_messages"].to_numpy(dtype=float)),
              categorical_feature=cats)
    return model, xapply


def crossfit_message_proxy(frame: pd.DataFrame, seed: int, grouped: bool = False):
    if grouped:
        splits = list(GroupKFold(5).split(frame, groups=frame.seller_id))
    else:
        splits = list(KFold(5, shuffle=True, random_state=seed).split(frame))
    pred = np.full(len(frame), np.nan)
    models = []
    for fold, (itr, iva) in enumerate(splits, 1):
        model, xval = fit_message_model(frame.iloc[itr], frame.iloc[iva], seed + fold)
        pred[iva] = model.predict(xval)
        models.append(model)
    return pred, models


def full_fold_message_proxy(fit: pd.DataFrame, apply: pd.DataFrame, seed: int, grouped: bool = False):
    """Train five 80% auxiliary models, matching the OOF feature construction."""
    oof, models = crossfit_message_proxy(fit, seed, grouped=grouped)
    features = message_features(apply)
    preds = []
    for fold, model in enumerate(models, 1):
        x = features.copy()
        cats = list(x.select_dtypes(include=["object", "string", "category"]).columns)
        # Recover training category levels from the auxiliary model's Booster.
        train_meta = model.booster_.pandas_categorical
        # LightGBM category order follows the categorical columns in the original frame.
        for col, levels_list in zip(cats, train_meta):
            levels = pd.Index(levels_list)
            values = x[col].astype("string")
            x[col] = pd.Categorical(values.where(values.isin(levels), pd.NA), categories=levels)
        preds.append(model.predict(x))
    return oof, np.mean(preds, axis=0), models


def primary_matrices(xfit, xapply):
    cats = list(xfit.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in xfit.columns if c not in cats]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    return prep.fit_transform(xfit), prep.transform(xapply)


def error_diagnostics(frame: pd.DataFrame, y: np.ndarray, pred: np.ndarray, label: str):
    negotiable = frame.price_firm.to_numpy() == 0
    errors = np.abs(y[negotiable] - pred[negotiable])
    q90 = float(np.quantile(errors, 0.90))
    top = negotiable.copy()
    top[negotiable] = errors >= q90
    numeric = ["price_mad", "reg_year", "km", "engine_l", "fiscal_power", "seller_n_ads",
               "seller_since_months", "n_photos", "title_length", "desc_length", "lat", "lon"]
    profiles = []
    for col in numeric:
        a = pd.to_numeric(frame.loc[top, col], errors="coerce")
        b = pd.to_numeric(frame.loc[negotiable & ~top, col], errors="coerce")
        profiles.append({"feature": col, "top_error_median": float(a.median()),
                         "other_median": float(b.median()), "top_error_missing_rate": float(a.isna().mean()),
                         "other_missing_rate": float(b.isna().mean())})
    categories = []
    for col in ["seller_type", "city", "make", "model", "fuel", "body_type", "origin", "service_history"]:
        tab = frame.loc[negotiable].assign(_group=frame.loc[negotiable, col].fillna("__NA__").astype(str),
                                            _error=errors)
        for group, rows in tab.groupby("_group"):
            if len(rows) >= 50:
                mask = negotiable & (frame[col].fillna("__NA__").astype(str).to_numpy() == str(group))
                categories.append({"feature": col, "group": str(group), "n": len(rows),
                                   "mae": float(mean_absolute_error(y[mask], pred[mask])),
                                   "median_abs_error": float(np.median(np.abs(y[mask] - pred[mask])))})
    categories.sort(key=lambda r: r["mae"], reverse=True)
    return {"model": label, "n_negotiable": int(negotiable.sum()), "top_decile_threshold": q90,
            "top_decile_n": int(top.sum()),
            "top_decile_mae": float(mean_absolute_error(y[top], pred[top])),
            "other_negotiable_mae": float(mean_absolute_error(y[negotiable & ~top], pred[negotiable & ~top])),
            "top_error_profiles": profiles, "worst_supported_groups": categories[:25]}


def evaluate_seed(train: pd.DataFrame, y: np.ndarray, seed: int, grouped: bool = False):
    if grouped:
        folds = list(GroupKFold(5).split(train, y, groups=train.seller_id))
    else:
        folds = list(KFold(5, shuffle=True, random_state=seed).split(train))
    base_oof, proxy_oof = np.full(len(y), np.nan), np.full(len(y), np.nan)
    aux_metrics = []
    started = time.perf_counter()
    for fold, (itr, iva) in enumerate(folds, 1):
        fit, val = train.iloc[itr], train.iloc[iva]
        nmsg_fit_oof, nmsg_val_pred, aux_models = full_fold_message_proxy(fit, val, seed + fold * 100, grouped=grouped)
        observed = val.n_messages.notna().to_numpy()
        if observed.any():
            actual = np.log1p(val.loc[observed, "n_messages"].to_numpy(dtype=float))
            pred_log = nmsg_val_pred[observed]
            aux_metrics.append({"fold": fold, "observed_n": int(observed.sum()),
                                "log_mae": float(mean_absolute_error(actual, pred_log)),
                                "log_correlation": float(np.corrcoef(actual, pred_log)[0, 1])})
        xfit = add_features(fit, ("age_price",))
        xval = add_features(val, ("age_price",))
        xfit, xval = add_relative_price(fit, val, xfit, xval)
        a_base, b_base = primary_matrices(xfit, xval)
        xfit_proxy = xfit.copy()
        xval_proxy = xval.copy()
        xfit_proxy["pred_log_n_messages"] = nmsg_fit_oof
        xval_proxy["pred_log_n_messages"] = nmsg_val_pred
        a_proxy, b_proxy = primary_matrices(xfit_proxy, xval_proxy)
        firm_fit = fit.price_firm.to_numpy() == 0
        firm_val = val.price_firm.to_numpy() == 0
        base_oof[iva[~firm_val]] = 0.0
        proxy_oof[iva[~firm_val]] = 0.0
        params = dict(HGB_PARAMS); params["random_state"] = seed
        base = HistGradientBoostingRegressor(**params).fit(a_base[firm_fit], y[itr][firm_fit])
        base_oof[iva[firm_val]] = np.maximum(0, base.predict(b_base[firm_val]))
        proxy = HistGradientBoostingRegressor(**params).fit(a_proxy[firm_fit], y[itr][firm_fit])
        proxy_oof[iva[firm_val]] = np.maximum(0, proxy.predict(b_proxy[firm_val]))
        print(f"seed={seed} fold={fold} baseline and n_messages proxy complete", flush=True)
    def scores(oof):
        foldscores = [mean_absolute_error(y[v], oof[v]) for _, v in folds]
        return {"oof_mae": float(mean_absolute_error(y, oof)), "fold_mae": np.round(foldscores, 4).tolist(),
                "fold_std": float(np.std(foldscores, ddof=1))}
    base_score, proxy_score = scores(base_oof), scores(proxy_oof)
    return {"seed": seed, "validation": "GroupKFold by seller_id" if grouped else f"KFold seed {seed}",
            "reference_segmented_model": base_score,
            "n_messages_proxy_model": proxy_score,
            "same_fold_gain": base_score["oof_mae"] - proxy_score["oof_mae"],
            "aux_log_count_validation": aux_metrics,
            "negotiable_error_analysis": [error_diagnostics(train, y, base_oof, "reference"),
                                          error_diagnostics(train, y, proxy_oof, "n_messages proxy")],
            "seconds": round(time.perf_counter() - started, 2)}


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    results = json.loads((ROOT / "models" / "n_messages_proxy_research_20261213.json").read_text(encoding="utf-8"))
    for seed, grouped in [(2026, False), (42, True)]:
        result = evaluate_seed(train, y, seed, grouped=grouped)
        results.append(result)
        out = ROOT / "models" / "n_messages_proxy_research_20261213.json"
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
    print("Saved models/n_messages_proxy_research_20261213.json")


if __name__ == "__main__":
    main()
