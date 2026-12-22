"""Missingness, mileage segmentation, local models, and strict residual nesting.

Uses only competition train.csv and the three established outer CV protocols.
All transformations and auxiliary targets are constructed inside outer folds.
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
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from kit.data import DATA, ROOT, TARGET
from kit.research_advanced_candidates import price_gap_fold, hgb_fit
from kit.research_features import HGB_PARAMS, add_features, add_relative_price
from kit.research_four_hypotheses import (
    lgb_frame, price_aux_fit, price_model_features, protocol_result, splits_for,
)

PROTOCOLS = [("KFold_42", 42, False), ("KFold_2025", 2025, False), ("GroupKFold_seller", 2026, True)]
RESIDUAL_PARAMS = dict(loss="quantile", quantile=0.5, max_iter=120, max_leaf_nodes=7,
                       min_samples_leaf=45, learning_rate=0.04, l2_regularization=8,
                       early_stopping=False)


def prep_dense(a, b):
    cats = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in a.columns if c not in cats]
    tr = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    return tr.fit_transform(a), tr.transform(b)


def _partitions(df, seed, grouped, n_splits):
    if grouped:
        return list(GroupKFold(n_splits).split(df, groups=df.seller_id))
    return list(KFold(n_splits, shuffle=True, random_state=seed).split(df))


def strict_price_gap(fit, apply, seed, grouped, n_splits=3):
    """Price OOF features whose price model excludes each represented row."""
    pf = np.full(len(fit), np.nan)
    pv = []
    for j, (ia, ib) in enumerate(_partitions(fit, seed, grouped, n_splits)):
        pred, model = price_aux_fit(fit.iloc[ia], fit.iloc[ib], seed + 31 * j + 1)
        pf[ib] = pred
        xa = price_model_features(apply)
        cats = list(xa.select_dtypes(include=["object", "string", "category"]).columns)
        for c, levels in zip(cats, model.booster_.pandas_categorical):
            vals = xa[c].astype("string")
            lev = pd.Index(levels)
            xa[c] = pd.Categorical(vals.where(vals.isin(lev), pd.NA), categories=lev)
        pv.append(model.predict(xa))
    return pf, np.mean(pv, axis=0)


def strict_gap_features(fit, apply, seed, grouped, n_splits=3):
    pfit, papply = strict_price_gap(fit, apply, seed, grouped, n_splits)
    xf, xa = add_features(fit, ("age_price",)), add_features(apply, ("age_price",))
    xf, xa = add_relative_price(fit, apply, xf, xa)
    xf["market_log_price_gap_oof"] = np.log1p(fit.price_mad.to_numpy(float)) - pfit
    xa["market_log_price_gap_oof"] = np.log1p(apply.price_mad.to_numpy(float)) - papply
    return xf, xa


def missing_features(x, raw):
    z = x.copy()
    cols = [c for c in raw.columns if c not in ["id", TARGET, "n_messages"]]
    flags = raw[cols].isna().astype("int8")
    flags.columns = ["was_missing__" + c for c in flags.columns]
    z = pd.concat([z, flags.set_axis(z.index)], axis=1)
    z["missing_count_all"] = flags.sum(axis=1).to_numpy()
    old = (raw.reg_year.to_numpy() <= 2011).astype(float)
    km_miss = raw.km.isna().to_numpy(dtype=float)
    gap = z.market_log_price_gap_oof.to_numpy(float)
    z["km_missing_x_old"] = km_miss * old
    z["km_missing_x_gap"] = km_miss * gap
    z["km_missing_x_log_price"] = km_miss * z.log_price.to_numpy(float)
    z["old_x_gap"] = old * gap
    return z


def fit_hgb_matrix(a, xfit, yfit, seed):
    mask = xfit.price_firm.to_numpy() == 0
    cfg = dict(HGB_PARAMS); cfg["random_state"] = seed
    return HistGradientBoostingRegressor(**cfg).fit(a[mask], yfit[mask])


def segment_predictions(a, b, xfit, val, yfit, baseline, seed):
    flex = xfit.price_firm.to_numpy() == 0
    vflex = val.price_firm.to_numpy() == 0
    km_miss = xfit.km.isna().to_numpy()
    vkm_miss = val.km.isna().to_numpy()
    old = xfit.reg_year.to_numpy() <= 2011
    vold = val.reg_year.to_numpy() <= 2011
    definitions = {
        "specialist_km_missing": (km_miss, vkm_miss),
        "specialist_old_2011_or_earlier": (old, vold),
    }
    out = {}
    for name, (group, vgroup) in definitions.items():
        pred = baseline.copy()
        tr = flex & group
        va = vflex & vgroup
        if tr.sum() < 80:
            continue
        cfg = dict(HGB_PARAMS); cfg["random_state"] = seed + 19
        m = HistGradientBoostingRegressor(**cfg).fit(a[tr], yfit[tr])
        pred[va] = np.maximum(0, m.predict(b[va]))
        out[name] = pred
    # Three mutually exclusive negotiable-price segments.
    tr_code = np.where(km_miss, 0, np.where(old, 1, 2))
    va_code = np.where(vkm_miss, 0, np.where(vold, 1, 2))
    pred = baseline.copy()
    counts = {}
    for code, label in enumerate(["missing_km", "observed_km_old", "observed_km_newer"]):
        tr = flex & (tr_code == code)
        va = vflex & (va_code == code)
        counts[label] = int(tr.sum())
        if tr.sum() < 80 or not va.any():
            continue
        cfg = dict(HGB_PARAMS); cfg["random_state"] = seed + 31 + code
        m = HistGradientBoostingRegressor(**cfg).fit(a[tr], yfit[tr])
        pred[va] = np.maximum(0, m.predict(b[va]))
    out["specialist_three_segments"] = pred
    return out, counts


def fit_km_imputer_outer(fit, val, seed, grouped):
    """Train-only log-km imputation; missing training values get inner-OOF values."""
    xmiss_fit = fit.km.isna().to_numpy()
    xmiss_val = val.km.isna().to_numpy()
    km_fit = fit.km.to_numpy(float).copy()
    km_val = val.km.to_numpy(float).copy()
    observed_errors = []
    models = []
    splits = _partitions(fit, seed + 99, grouped, 3)
    for j, (ia, ib) in enumerate(splits):
        train_obs = ia[fit.km.iloc[ia].notna().to_numpy()]
        held_obs = ib[fit.km.iloc[ib].notna().to_numpy()]
        held_missing = ib[fit.km.iloc[ib].isna().to_numpy()]
        if len(train_obs) < 100:
            continue
        xa, xb, cats = lgb_frame(price_model_features(fit.iloc[train_obs]),
                                 price_model_features(fit.iloc[np.r_[held_obs, held_missing]]))
        m = LGBMRegressor(objective="regression_l1", n_estimators=260, num_leaves=15,
                          learning_rate=0.03, min_child_samples=40, reg_lambda=5,
                          verbosity=-1, n_jobs=4, random_state=seed + j)
        m.fit(xa, np.log1p(fit.km.iloc[train_obs].to_numpy(float)), categorical_feature=cats)
        if len(held_obs):
            pp = np.maximum(0, np.expm1(m.predict(xb.iloc[:len(held_obs)])))
            observed_errors.extend((fit.km.iloc[held_obs].to_numpy(float) - pp).tolist())
        if len(held_missing):
            offset = len(held_obs)
            km_fit[held_missing] = np.maximum(0, np.expm1(m.predict(xb.iloc[offset:])))
        models.append(m)
    if models and xmiss_val.any():
        # Average inner models, each of which was trained without its held-out rows.
        xv = price_model_features(val.loc[xmiss_val])
        pp = []
        for m in models:
            cats = list(xv.select_dtypes(include=["object", "string", "category"]).columns)
            for c, levels in zip(cats, m.booster_.pandas_categorical):
                vals = xv[c].astype("string"); lev = pd.Index(levels)
                xv[c] = pd.Categorical(vals.where(vals.isin(lev), pd.NA), categories=lev)
            pp.append(np.maximum(0, np.expm1(m.predict(xv))))
        km_val[xmiss_val] = np.mean(pp, axis=0)
    return km_fit, km_val, (float(np.mean(np.abs(observed_errors))) if observed_errors else None)


def replace_km_features(x, raw, km_values):
    z = x.copy()
    z["km"] = km_values
    z["km_missing_flag"] = raw.km.isna().astype("int8").to_numpy()
    z["log_km"] = np.log1p(np.maximum(0, km_values))
    age = (2026 - raw.reg_year.to_numpy(float)).clip(0)
    z["km_per_year"] = km_values / np.maximum(age, 1)
    z["age_x_log_km"] = age * z.log_km.to_numpy(float)
    z["km_x_price"] = z.log_km.to_numpy(float) * z.log_price.to_numpy(float)
    return z


def local_knn(fit, val, yfit, k):
    categorical = ["make", "model", "fuel", "gearbox", "seller_type"]
    numeric = pd.DataFrame(index=fit.index)
    for df, out in [(fit, numeric)]:
        out["log_price"] = np.log1p(df.price_mad.clip(lower=0))
        out["age"] = (2026 - df.reg_year).clip(lower=0)
        out["log_km"] = np.log1p(df.km.clip(lower=0))
        out["km_missing"] = df.km.isna().astype(float)
        out["engine_l"] = df.engine_l
        out["fiscal_power"] = df.fiscal_power
    nval = pd.DataFrame(index=val.index)
    nval["log_price"] = np.log1p(val.price_mad.clip(lower=0))
    nval["age"] = (2026 - val.reg_year).clip(lower=0)
    nval["log_km"] = np.log1p(val.km.clip(lower=0))
    nval["km_missing"] = val.km.isna().astype(float)
    nval["engine_l"] = val.engine_l
    nval["fiscal_power"] = val.fiscal_power
    cats_fit, cats_val = fit[categorical].copy(), val[categorical].copy()
    for c in categorical:
        cats_fit[c] = cats_fit[c].fillna("__NA__").astype(str)
        cats_val[c] = cats_val[c].fillna("__NA__").astype(str)
    pre = ColumnTransformer([
        ("num", PipelineNum(), list(numeric.columns)),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), categorical),
    ], sparse_threshold=0.3)
    # Assemble before fitting transforms; only negotiable rows are neighbor references.
    xa = pd.concat([numeric, cats_fit.set_axis(numeric.index)], axis=1)
    xb = pd.concat([nval, cats_val.set_axis(nval.index)], axis=1)
    mask = fit.price_firm.to_numpy() == 0
    xa = xa.loc[mask]
    yy = yfit[mask]
    aa = pre.fit_transform(xa)
    bb = pre.transform(xb)
    nn = NearestNeighbors(n_neighbors=min(k, len(yy)), algorithm="brute", metric="euclidean", n_jobs=4)
    nn.fit(aa)
    dist, ix = nn.kneighbors(bb)
    w = 1 / np.maximum(dist, 1e-5)
    order = np.argsort(yy[ix], axis=1)
    vals = np.take_along_axis(yy[ix], order, axis=1)
    weights = np.take_along_axis(w, order, axis=1)
    csum = np.cumsum(weights, axis=1)
    median_idx = np.argmax(csum >= 0.5 * csum[:, -1][:, None], axis=1)
    pred_flex = vals[np.arange(len(vals)), median_idx]
    pred = np.zeros(len(val), dtype=float)
    pred[val.price_firm.to_numpy() == 0] = np.maximum(0, pred_flex[val.price_firm.to_numpy() == 0])
    return pred


def PipelineNum():
    # Function name avoids a global sklearn Pipeline solely for this one preprocessor.
    from sklearn.pipeline import Pipeline
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("scale", StandardScaler())])


def missingness_summary(train):
    flex = train[train.price_firm.eq(0)]
    rows = []
    for c in train.columns:
        if c in ["id", "discount", "n_messages"]:
            continue
        miss = flex[c].isna()
        if not miss.any():
            continue
        a, b = flex.loc[miss, TARGET], flex.loc[~miss, TARGET]
        rows.append({"feature": c, "missing_n": int(miss.sum()), "missing_rate": float(miss.mean()),
                     "discount_missing_median": float(a.median()), "discount_present_median": float(b.median()),
                     "median_difference": float(a.median() - b.median()),
                     "discount_missing_mean": float(a.mean()), "discount_present_mean": float(b.mean())})
    return rows


def subgroup_mae(train, y, pred):
    d = train.copy()
    d["y"], d["pred"], d["abs_error"] = y, pred, np.abs(y - pred)
    d = d[d.price_firm.eq(0)].copy()
    d["km_missing"] = d.km.isna()
    d["old_2011_or_earlier"] = d.reg_year.le(2011)
    d["price_bin"] = pd.qcut(d.price_mad, 4, labels=False, duplicates="drop")
    d["year_bin"] = pd.cut(d.reg_year, [-np.inf, 2005, 2011, 2016, np.inf], labels=False)
    specs = {"all_flexible": np.ones(len(d), dtype=bool),
             "km_missing": d.km_missing.to_numpy(), "km_observed": ~d.km_missing.to_numpy(),
             "old": d.old_2011_or_earlier.to_numpy(), "newer": ~d.old_2011_or_earlier.to_numpy(),
             "old_and_km_missing": (d.old_2011_or_earlier & d.km_missing).to_numpy(),
             "seller_private": d.seller_type.eq("private").to_numpy(),
             "seller_dealer": d.seller_type.eq("dealer").to_numpy()}
    out = {}
    for name, mask in specs.items():
        if mask.sum():
            out[name] = {"n": int(mask.sum()), "mae": float(d.loc[mask, "abs_error"].mean()),
                         "discount_median": float(d.loc[mask, "y"].median())}
    return out


def metric(name, y, pred, splits):
    return {"model": name, **protocol_result("", y, pred, splits)}


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(float)
    missing_summary = missingness_summary(train)
    all_results, saved_oof = [], {}
    for pname, seed, grouped in PROTOCOLS:
        splits = splits_for(train, seed, grouped)
        names = ["reference_current_oof_correction", "reference_strict_nested_oof_correction",
                 "explicit_missingness_interactions", "specialist_km_missing",
                 "specialist_old_2011_or_earlier", "specialist_three_segments",
                 "oof_km_imputation", "weighted_knn_k15", "weighted_knn_k35"]
        oof = {n: np.full(len(train), np.nan) for n in names}
        fold_seg_counts, km_imp_mae, fold_seconds = [], [], []
        for fold, (itr, iva) in enumerate(splits, 1):
            t0 = time.perf_counter()
            fit, val = train.iloc[itr].copy(), train.iloc[iva].copy()
            xf, xv, _, _ = price_gap_fold(fit, val, seed + fold * 100, grouped)
            a, b = prep_dense(xf, xv)
            base = hgb_fit(a, b, xf, val, y[itr], seed + fold, "percentage")
            oof["reference_current_oof_correction"][iva] = np.nan
            # Reproduce the existing candidate exactly, including its training-only
            # preprocessor fitted on the complete outer training portion.
            flex_ix = np.flatnonzero(fit.price_firm.to_numpy() == 0)
            inner = (list(GroupKFold(3).split(flex_ix, groups=fit.iloc[flex_ix].seller_id)) if grouped
                     else list(KFold(3, shuffle=True, random_state=seed + 707 + fold).split(flex_ix)))
            old_oof = np.full(len(fit), np.nan)
            for j, (ia, ib) in enumerate(inner):
                tri, hoi = flex_ix[ia], flex_ix[ib]
                cfg = dict(HGB_PARAMS); cfg["random_state"] = seed + fold * 1000 + j
                m = HistGradientBoostingRegressor(**cfg).fit(a[tri], y[itr][tri])
                old_oof[hoi] = np.maximum(0, m.predict(a[hoi]))
            rows = np.flatnonzero(np.isfinite(old_oof))
            residual = y[itr][rows] - old_oof[rows]
            cols = [c for c in ["market_log_price_gap_oof", "vehicle_age", "log_km", "price_mad", "reg_year", "km"] if c in xf]
            tm = xf.iloc[rows][cols].copy(); vm = xv[cols].copy()
            tm["base_oof_prediction"] = old_oof[rows]; vm["base_oof_prediction"] = base
            rmodel = HistGradientBoostingRegressor(**RESIDUAL_PARAMS, random_state=seed + fold).fit(tm, residual)
            best = base.copy(); maskv = val.price_firm.to_numpy() == 0
            best[maskv] = np.maximum(0, base[maskv] + rmodel.predict(vm.loc[maskv]))
            oof["reference_current_oof_correction"][iva] = best

            # Strict nesting: every inner held row's price model, preprocessing,
            # discount model and residual features are fitted without that row.
            strict_oof = np.full(len(fit), np.nan)
            strict_meta_x = {}
            for j, (ia, ib) in enumerate(inner):
                tri, hoi = flex_ix[ia], flex_ix[ib]
                xtri, xhoi = strict_gap_features(fit.iloc[tri], fit.iloc[hoi], seed + fold * 10000 + j, grouped, 3)
                ai, bi = prep_dense(xtri, xhoi)
                cfg = dict(HGB_PARAMS); cfg["random_state"] = seed + fold * 1000 + j
                mi = HistGradientBoostingRegressor(**cfg).fit(ai, y[itr][tri])
                ph = np.maximum(0, mi.predict(bi))
                strict_oof[hoi] = ph
                strict_meta_x.update({int(h): xhoi.iloc[k][cols].to_dict() | {"base_oof_prediction": float(ph[k])}
                                      for k, h in enumerate(hoi)})
            strict_rows = np.flatnonzero(np.isfinite(strict_oof))
            strict_resid = y[itr][strict_rows] - strict_oof[strict_rows]
            strict_train_meta = pd.DataFrame([strict_meta_x[int(i)] for i in strict_rows])
            strict_val_meta = xv[cols].copy(); strict_val_meta["base_oof_prediction"] = base
            strict_model = HistGradientBoostingRegressor(**RESIDUAL_PARAMS, random_state=seed + fold).fit(strict_train_meta, strict_resid)
            strict = base.copy(); strict_val = val.price_firm.to_numpy() == 0
            strict[strict_val] = np.maximum(
                0, base[strict_val] + strict_model.predict(strict_val_meta.loc[strict_val]))
            oof["reference_strict_nested_oof_correction"][iva] = strict

            # Missingness indicators/interactions and subgroup experts.
            xmf, xmv = missing_features(xf, fit), missing_features(xv, val)
            am, bm = prep_dense(xmf, xmv)
            mm = fit_hgb_matrix(am, xmf, y[itr], seed + fold)
            pm = base.copy(); pm[maskv] = np.maximum(0, mm.predict(bm[maskv]))
            oof["explicit_missingness_interactions"][iva] = pm
            seg, counts = segment_predictions(a, b, xf, val, y[itr], base, seed + fold)
            for k, p in seg.items(): oof[k][iva] = p
            fold_seg_counts.append(counts)

            # Nested mileage imputation: missing training rows receive predictions
            # from an imputer fit on other outer-training rows; outer validation is excluded.
            kmfit, kmval, kmerr = fit_km_imputer_outer(fit, val, seed + fold, grouped)
            km_imp_mae.append(kmerr)
            xi_f = replace_km_features(xf, fit, kmfit)
            xi_v = replace_km_features(xv, val, kmval)
            ai, bi = prep_dense(xi_f, xi_v)
            imp_model = fit_hgb_matrix(ai, xi_f, y[itr], seed + fold)
            pi = base.copy(); pi[maskv] = np.maximum(0, imp_model.predict(bi[maskv]))
            oof["oof_km_imputation"][iva] = pi

            # Weighted local median over similar negotiable-price ads.
            oof["weighted_knn_k15"][iva] = local_knn(fit, val, y[itr], 15)
            oof["weighted_knn_k35"][iva] = local_knn(fit, val, y[itr], 35)
            fold_seconds.append(round(time.perf_counter() - t0, 2))
            print(f"{pname}: advanced missingness fold {fold}/5 complete ({fold_seconds[-1]}s)", flush=True)

        metrics = {}
        for name, pred in oof.items():
            folds_mae = [mean_absolute_error(y[v], pred[v]) for _, v in splits]
            metrics[name] = {"mae": float(mean_absolute_error(y, pred)), "fold_mae": np.round(folds_mae, 4).tolist(),
                             "fold_std": float(np.std(folds_mae, ddof=1)),
                             "subgroups": subgroup_mae(train, y, pred)}
        record = {"protocol": pname, "models": metrics, "segment_train_counts_by_fold": fold_seg_counts,
                  "km_imputer_oof_mae_mad": km_imp_mae, "fold_seconds": fold_seconds,
                  "total_seconds": round(sum(fold_seconds), 2)}
        all_results.append(record); saved_oof[pname] = oof
        out_path = ROOT / "models" / "missingness_local_results_20261213.json"
        out_path.write_text(json.dumps({"missingness_target_associations": missing_summary,
                                       "protocol_results": all_results}, indent=2), encoding="utf-8")
        print(json.dumps(record, indent=2), flush=True)

    # Select KNN blend weight on seed-42 only and carry the choice to confirmations.
    ref = saved_oof["KFold_42"]["reference_current_oof_correction"]
    knn = {k: [] for k in [15, 35]}
    split42 = splits_for(train, 42, False)
    for k in knn:
        choices = []
        for w in [0.1, 0.2, 0.35, 0.5]:
            mix = (1-w)*ref + w*saved_oof["KFold_42"][f"weighted_knn_k{k}"]
            choices.append((mean_absolute_error(y, mix), w))
        knn[k] = min(choices)
    blends = []
    for k, (_, w) in knn.items():
        for pname, _, _ in PROTOCOLS:
            mixed = (1-w)*saved_oof[pname]["reference_current_oof_correction"] + w*saved_oof[pname][f"weighted_knn_k{k}"]
            splits = splits_for(train, next(s for n,s,g in PROTOCOLS if n == pname), next(g for n,s,g in PROTOCOLS if n == pname))
            blends.append({"protocol": pname, "knn_k": k, "knn_weight_selected_on_KFold42": w,
                           **protocol_result(pname, y, mixed, splits)})
    out_path = ROOT / "models" / "missingness_local_results_20261213.json"
    data = json.loads(out_path.read_text(encoding="utf-8"))
    data["fixed_knn_blends_selected_on_seed42"] = blends
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Saved models/missingness_local_results_20261213.json", flush=True)


if __name__ == "__main__":
    main()
