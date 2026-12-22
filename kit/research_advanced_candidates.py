"""Advanced follow-up: amount targets, multitask n_messages, ensembles and OOF errors.

All candidate features are derived within each outer training fold. n_messages is
used only as a masked auxiliary target in the multitask model, never as an input.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder

from kit.data import DATA, ROOT, TARGET
from kit.research_features import add_features, add_relative_price, HGB_PARAMS
from kit.research_four_hypotheses import crossfit_expected_price, lgb_frame, protocol_result, splits_for

SEEDS = [("KFold_42", 42, False), ("KFold_2025", 2025, False), ("GroupKFold_seller", 2026, True)]
HGB_PARAMS_FINAL = dict(HGB_PARAMS)


def add_gap_interactions(x: pd.DataFrame):
    z = x.copy()
    gap = z.market_log_price_gap_oof
    age = z.vehicle_age
    logkm = z.log_km
    seller_ads = np.log1p(z.seller_n_ads.clip(lower=0))
    private = (z.seller_type == "private").astype(float)
    z["gap_positive"] = np.maximum(gap, 0)
    z["gap_negative_magnitude"] = np.maximum(-gap, 0)
    z["gap_squared"] = np.clip(gap, -2, 2) ** 2
    z["gap_x_age"] = gap * age
    z["gap_x_logkm"] = gap * logkm
    z["gap_x_private"] = gap * private
    z["gap_x_seller_scale"] = gap * seller_ads
    return z


def dense_preprocess(xfit, xval):
    cats = list(xfit.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in xfit.columns if c not in cats]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    return prep.fit_transform(xfit), prep.transform(xval), prep


def hgb_fit(aa, bb, xfit, val, yfit, seed, target="percentage"):
    fit_mask = xfit.price_firm.to_numpy() == 0
    val_mask = val.price_firm.to_numpy() == 0
    yfit = np.asarray(yfit, dtype=float)
    cfg = dict(HGB_PARAMS_FINAL); cfg["random_state"] = seed
    model = HistGradientBoostingRegressor(**cfg).fit(aa[fit_mask], yfit[fit_mask])
    pred = np.zeros(len(val), dtype=float)
    if target == "money":
        amount = np.maximum(0, model.predict(bb[val_mask]))
        pred[val_mask] = 100 * amount / val.loc[val_mask, "price_mad"].to_numpy(dtype=float)
    else:
        pred[val_mask] = np.maximum(0, model.predict(bb[val_mask]))
    return pred


def lgb_fit(xfit, xval, val, yfit, seed, target):
    a, b, cats = lgb_frame(xfit, xval)
    fit_mask = xfit.price_firm.to_numpy() == 0
    val_mask = val.price_firm.to_numpy() == 0
    if target == "money":
        yy = yfit * xfit.price_mad.to_numpy(dtype=float) / 100
        params = dict(objective="mae", n_estimators=650, num_leaves=15, learning_rate=0.025,
                      min_child_samples=60, reg_lambda=4, verbosity=-1, n_jobs=4, random_state=seed)
    else:
        yy = yfit
        params = dict(objective="mae", n_estimators=650, num_leaves=15, learning_rate=0.025,
                      min_child_samples=60, reg_lambda=4, verbosity=-1, n_jobs=4, random_state=seed)
    model = LGBMRegressor(**params).fit(a.loc[fit_mask], yy[fit_mask], categorical_feature=cats)
    pred = np.zeros(len(val), dtype=float)
    raw = model.predict(b.loc[val_mask])
    if target == "money":
        pred[val_mask] = 100 * np.maximum(0, raw) / val.loc[val_mask, "price_mad"].to_numpy(dtype=float)
    else:
        pred[val_mask] = np.maximum(0, raw)
    return pred


def catboost_fit(xfit, xval, val, yfit, seed):
    a, b = xfit.copy(), xval.copy()
    cats = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    for col in cats:
        a[col] = a[col].fillna("__MISSING__").astype(str)
        b[col] = b[col].fillna("__MISSING__").astype(str)
    fit_mask = xfit.price_firm.to_numpy() == 0
    val_mask = val.price_firm.to_numpy() == 0
    model = CatBoostRegressor(loss_function="MAE", iterations=500, depth=6, learning_rate=0.04,
                              l2_leaf_reg=5, verbose=False, thread_count=4, random_seed=seed,
                              allow_writing_files=False)
    model.fit(a.loc[fit_mask], yfit[fit_mask], cat_features=cats)
    pred = np.zeros(len(val), dtype=float)
    pred[val_mask] = np.maximum(0, model.predict(b.loc[val_mask]))
    return pred


def multitask_fit(aa, bb, xfit, raw_fit, val, yfit, seed):
    # CatBoost vector-valued trees share splits across targets. Missing auxiliary
    # labels are masked by MultiRMSEWithMissingValues; n_messages is not an input.
    fit_mask = xfit.price_firm.to_numpy() == 0
    y_discount = np.asarray(yfit, dtype=float).copy()
    y_discount[~fit_mask] = np.nan
    # xfit deliberately excludes n_messages from predictors; read auxiliary
    # labels from the raw outer-training rows only.
    msg = raw_fit.n_messages.to_numpy(dtype=float)
    y_messages = np.log1p(np.maximum(msg, 0))
    y_messages[pd.isna(msg)] = np.nan
    mean_disc, std_disc = float(np.nanmean(y_discount)), float(np.nanstd(y_discount))
    mean_msg, std_msg = float(np.nanmean(y_messages)), float(np.nanstd(y_messages))
    y_matrix = np.column_stack([(y_discount - mean_disc) / max(std_disc, 1e-8),
                                (y_messages - mean_msg) / max(std_msg, 1e-8)])
    model = CatBoostRegressor(loss_function="MultiRMSEWithMissingValues", iterations=400, depth=6,
                              learning_rate=0.04, l2_leaf_reg=8, verbose=False, thread_count=4,
                              random_seed=seed, allow_writing_files=False)
    model.fit(aa, y_matrix)
    raw = np.asarray(model.predict(bb))
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError(f"Expected two-output prediction; got {raw.shape}")
    pred = np.zeros(len(val), dtype=float)
    mask = val.price_firm.to_numpy() == 0
    pred[mask] = np.maximum(0, raw[mask, 0] * std_disc + mean_disc)
    return pred


def price_gap_fold(fit, val, seed, grouped):
    pfit, pval = crossfit_expected_price(fit, val, seed, grouped)
    xfit = add_features(fit, ("age_price",)); xval = add_features(val, ("age_price",))
    xfit, xval = add_relative_price(fit, val, xfit, xval)
    xfit["market_log_price_gap_oof"] = np.log1p(fit.price_mad.to_numpy(dtype=float)) - pfit
    xval["market_log_price_gap_oof"] = np.log1p(val.price_mad.to_numpy(dtype=float)) - pval
    return xfit, xval, pfit, pval


def diagnostics(train, y, pred, gap, splits):
    mask = train.price_firm.to_numpy() == 0
    d = pd.DataFrame({"discount": y[mask], "pred": pred[mask],
                      "gap": gap[mask], "price": train.price_mad.to_numpy(dtype=float)[mask],
                      "year": train.reg_year.to_numpy(dtype=float)[mask], "km": train.km.to_numpy(dtype=float)[mask],
                      "km_missing": train.km.isna().to_numpy()[mask]})
    d["residual"] = d.discount - d.pred
    d["abs_error"] = np.abs(d.discount - d.pred)
    try:
        d["gap_decile"] = pd.qcut(d.gap, 10, labels=False, duplicates="drop")
        gap_bins = d.groupby("gap_decile", observed=True).agg(n=("discount", "size"),
            median_gap=("gap", "median"), median_discount=("discount", "median"),
            mean_discount=("discount", "mean"), candidate_mae=("abs_error", "mean"),
            mean_oof_residual=("residual", "mean")).reset_index().to_dict("records")
    except ValueError:
        gap_bins = []
    err_top = d.abs_error >= d.abs_error.quantile(0.9)
    return {"gap_discount_spearman": float(d.gap.corr(d.discount, method="spearman")),
            "residual_gap_spearman": float(d.gap.corr(d.residual, method="spearman")),
            "gap_decile_diagnostics": gap_bins,
            "largest_error_decile": {"n": int(err_top.sum()), "median_price": float(d.loc[err_top,"price"].median()),
                 "median_year": float(d.loc[err_top,"year"].median()),
                 "km_missing_rate": float(d.loc[err_top,"km_missing"].mean()),
                 "mae": float(d.loc[err_top,"abs_error"].mean())}}


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    results = []
    all_oof_for_blends = {}
    for protocol, seed, grouped in SEEDS:
        splits = splits_for(train, seed, grouped)
        names = ["hgb_gap", "hgb_amount", "lgbm_gap", "lgbm_amount", "catboost_gap", "hgb_gap_interactions"]
        if protocol == "KFold_42":
            names.append("catboost_multitask_n_messages")
        oof = {n: np.full(len(train), np.nan) for n in names}
        gaps = np.full(len(train), np.nan)
        price_mae = []
        started = time.perf_counter()
        multitask_error = None
        for fold, (itr, iva) in enumerate(splits, 1):
            fit, val = train.iloc[itr], train.iloc[iva]
            xfit, xval, pfit, pval = price_gap_fold(fit, val, seed + fold * 100, grouped)
            gaps[iva] = np.log1p(val.price_mad.to_numpy(dtype=float)) - pval
            price_mae.append(mean_absolute_error(np.log1p(val.price_mad), pval))
            aa, bb, prep = dense_preprocess(xfit, xval)
            oof["hgb_gap"][iva] = hgb_fit(aa, bb, xfit, val, y[itr], seed, "percentage")
            money_target = y[itr] * fit.price_mad.to_numpy(dtype=float) / 100
            oof["hgb_amount"][iva] = hgb_fit(aa, bb, xfit, val, money_target, seed, "money")
            oof["lgbm_gap"][iva] = lgb_fit(xfit, xval, val, y[itr], seed, "percentage")
            oof["lgbm_amount"][iva] = lgb_fit(xfit, xval, val, y[itr], seed, "money")
            oof["catboost_gap"][iva] = catboost_fit(xfit, xval, val, y[itr], seed)
            xa_int, xb_int = add_gap_interactions(xfit), add_gap_interactions(xval)
            ai, bi, _ = dense_preprocess(xa_int, xb_int)
            oof["hgb_gap_interactions"][iva] = hgb_fit(ai, bi, xa_int, val, y[itr], seed, "percentage")
            if protocol == "KFold_42":
                try:
                    oof["catboost_multitask_n_messages"][iva] = multitask_fit(aa, bb, xfit, fit, val, y[itr], seed)
                except Exception as exc:
                    multitask_error = f"{type(exc).__name__}: {exc}"
                    print(f"Multitask unsupported/failed: {multitask_error}", flush=True)
                    oof.pop("catboost_multitask_n_messages", None)
                    names.remove("catboost_multitask_n_messages")
            print(f"{protocol}: advanced candidates fold {fold}/5 complete", flush=True)

        model_rows = []
        for name in names:
            fold_mae = [mean_absolute_error(y[v], oof[name][v]) for _, v in splits]
            model_rows.append({"model": name, "oof_mae": float(mean_absolute_error(y, oof[name])),
                               "fold_mae": np.round(fold_mae,4).tolist(),
                               "fold_std": float(np.std(fold_mae,ddof=1))})
        base_pred = oof["hgb_gap"]
        blends = []
        for name in names:
            if name == "hgb_gap":
                continue
            for w in [0.1,0.2,0.35,0.5,0.75]:
                mixed=(1-w)*base_pred+w*oof[name]
                fold_mae=[mean_absolute_error(y[v],mixed[v]) for _,v in splits]
                blends.append({"other_model":name,"other_weight":w,
                               "mae":float(mean_absolute_error(y,mixed)),
                               "fold_mae":np.round(fold_mae,4).tolist(),
                               "fold_std":float(np.std(fold_mae,ddof=1))})
        best_blend=min(blends,key=lambda r:r["mae"]) if blends else None
        gap_diag=diagnostics(train,y,oof["hgb_gap"],gaps,splits)
        record={"protocol":protocol,"baseline_price_firm_segmented_gap_model":protocol_result(protocol,y,base_pred,splits),
                "models":model_rows,"blend_grid_best_for_this_protocol":best_blend,
                "price_aux_log_mae_mean":float(np.mean(price_mae)),"oof_gap_residual_diagnostics":gap_diag,
                "multitask_error":multitask_error,"seconds":round(time.perf_counter()-started,2)}
        results.append(record)
        all_oof_for_blends[protocol]=oof
        print(json.dumps(record,indent=2),flush=True)
        out=ROOT/"models"/"advanced_candidate_results_20261213.json"
        out.write_text(json.dumps(results,indent=2),encoding="utf-8")

    # Select blend weight only on seed-42 OOF, then carry that fixed choice to the confirmations.
    if "KFold_42" in all_oof_for_blends:
        select=all_oof_for_blends["KFold_42"]
        yref=y
        choices=[]
        for model in select:
            if model=="hgb_gap": continue
            for w in [0.1,0.2,0.35,0.5,0.75]:
                mix=(1-w)*select["hgb_gap"]+w*select[model]
                choices.append((mean_absolute_error(yref,mix),model,w))
        if choices:
            _,selected,w=min(choices)
            confirmation=[]
            for protocol,oof in all_oof_for_blends.items():
                mix=(1-w)*oof["hgb_gap"]+w*oof[selected]
                splits=splits_for(train, next(s for n,s,g in SEEDS if n==protocol), next(g for n,s,g in SEEDS if n==protocol))
                confirmation.append({"protocol":protocol,"blend":"hgb_gap + "+selected,"other_weight":w,
                                     **protocol_result(protocol,y,mix,splits)})
            print("FIXED WEIGHT BLEND SELECTED ON SEED42",json.dumps(confirmation,indent=2),flush=True)
            out=ROOT/"models"/"advanced_candidate_results_20261213.json"
            results[-1]["fixed_seed42_selected_blend_confirmation"] = confirmation
            out.write_text(json.dumps(results,indent=2),encoding="utf-8")
    print("Saved models/advanced_candidate_results_20261213.json")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
        main()
