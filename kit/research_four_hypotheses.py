"""Four targeted hypotheses for the price_firm-segmented discount model.

Uses only train.csv/test.csv from the challenge. All transforms/statistics are
fit within the outer training fold. No submission is generated.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.metrics import brier_score_loss, mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from sklearn.ensemble import HistGradientBoostingRegressor

from kit.data import DATA, ROOT, TARGET
from kit.research_features import add_features, add_relative_price, HGB_PARAMS

SEED_PROTOCOLS = [("KFold_42", 42, False), ("KFold_2025", 2025, False), ("GroupKFold_seller", 2026, True)]
HGB_PROF = dict(HGB_PARAMS)


def profession_features(x: pd.DataFrame) -> pd.DataFrame:
    z = x.copy()
    ads = z.seller_n_ads.clip(lower=0)
    tenure = z.seller_since_months.clip(lower=0)
    photos = z.n_photos.clip(lower=0)
    desc = z.desc_length.clip(lower=0)
    title = z.title_length.clip(lower=0)
    dealer = (z.seller_type == "dealer").astype(float)
    private = (z.seller_type == "private").astype(float)
    z["seller_ads_log"] = np.log1p(ads)
    z["seller_tenure_log"] = np.log1p(tenure)
    z["seller_ads_per_year"] = ads / (tenure / 12 + 1)
    z["seller_years_per_ad"] = (tenure / 12 + 1) / (ads + 1)
    z["ad_detail_effort"] = np.log1p(desc) + 0.7 * np.log1p(photos) + 0.2 * np.log1p(title)
    z["desc_per_photo"] = desc / (photos + 1)
    z["photo_desc_balance"] = np.log1p(photos) - np.log1p(desc)
    z["seller_scale_x_verified"] = np.log1p(ads) * z.phone_verified
    z["seller_tenure_x_verified"] = np.log1p(tenure) * z.phone_verified
    z["dealer_ads_scale"] = dealer * np.log1p(ads)
    z["private_ads_scale"] = private * np.log1p(ads)
    z["dealer_tenure"] = dealer * np.log1p(tenure)
    z["private_tenure"] = private * np.log1p(tenure)
    z["dealer_ad_effort"] = dealer * z.ad_detail_effort
    z["private_ad_effort"] = private * z.ad_detail_effort
    z["verified_x_effort"] = z.phone_verified * z.ad_detail_effort
    z["fixed_x_professional"] = z.price_firm * dealer
    return z


def lgb_frame(fit: pd.DataFrame, apply: pd.DataFrame):
    a, b = fit.copy(), apply.copy()
    cats = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    for col in cats:
        levels = pd.Index(a[col].dropna().astype(str).unique())
        a[col] = pd.Categorical(a[col].astype("string"), categories=levels)
        values = b[col].astype("string")
        b[col] = pd.Categorical(values.where(values.isin(levels), pd.NA), categories=levels)
    return a, b, cats


def raw_predictors(df: pd.DataFrame, drop_price: bool = False):
    drop = ["id", TARGET, "n_messages"]
    if drop_price:
        drop.append("price_mad")
    return df.drop(columns=drop, errors="ignore").copy()


def price_model_features(df: pd.DataFrame):
    x = raw_predictors(df, drop_price=True)
    age = (2026 - df.reg_year).clip(lower=0)
    x["vehicle_age"] = age
    x["log_km"] = np.log1p(df.km.clip(lower=0))
    x["km_per_year"] = df.km / age.clip(lower=1)
    x["age_x_log_km"] = age * x["log_km"]
    x["log_seller_ads"] = np.log1p(df.seller_n_ads.clip(lower=0))
    x["log_seller_tenure"] = np.log1p(df.seller_since_months.clip(lower=0))
    x["log_desc_length"] = np.log1p(df.desc_length.clip(lower=0))
    x["desc_per_photo"] = df.desc_length / (df.n_photos + 1)
    return x


def splits_for(train: pd.DataFrame, seed: int, grouped: bool):
    if grouped:
        return list(GroupKFold(5).split(train, groups=train.seller_id))
    return list(KFold(5, shuffle=True, random_state=seed).split(train))


def fit_hgb_outer(fit: pd.DataFrame, val: pd.DataFrame, y_fit: np.ndarray,
                  seed: int, variant: str = "base"):
    xfit = add_features(fit, ("age_price",))
    xval = add_features(val, ("age_price",))
    xfit, xval = add_relative_price(fit, val, xfit, xval)
    if variant == "professional":
        xfit, xval = profession_features(xfit), profession_features(xval)
    cats = list(xfit.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in xfit.columns if c not in cats]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    a, b = prep.fit_transform(xfit), prep.transform(xval)
    mask_fit = fit.price_firm.to_numpy() == 0
    mask_val = val.price_firm.to_numpy() == 0
    params = dict(HGB_PROF); params["random_state"] = seed
    model = HistGradientBoostingRegressor(**params).fit(a[mask_fit], y_fit[mask_fit])
    pred = np.zeros(len(val), dtype=float)
    pred[mask_val] = np.maximum(0, model.predict(b[mask_val]))
    return pred


def protocol_result(name, y, pred, splits):
    folds = [mean_absolute_error(y[v], pred[v]) for _, v in splits]
    return {"protocol": name, "mae": float(mean_absolute_error(y, pred)),
            "fold_mae": np.round(folds, 4).tolist(), "fold_std": float(np.std(folds, ddof=1))}


def experiment_professional(train, y, name, seed, grouped):
    splits = splits_for(train, seed, grouped)
    pred = np.full(len(train), np.nan)
    for fold, (itr, iva) in enumerate(splits, 1):
        pred[iva] = fit_hgb_outer(train.iloc[itr], train.iloc[iva], y[itr], seed, "professional")
        print(f"{name}: fold {fold}/5 complete", flush=True)
    return protocol_result(name, y, pred, splits)


def classifier_fit(train_x, val_x, y_binary, seed):
    xa, xb, cats = lgb_frame(train_x, val_x)
    model = LGBMClassifier(objective="binary", n_estimators=350, num_leaves=15,
                           learning_rate=0.03, min_child_samples=35, reg_lambda=4,
                           verbosity=-1, n_jobs=4, random_state=seed)
    model.fit(xa, y_binary, categorical_feature=cats)
    return model.predict_proba(xb)[:, 1]


def lgb_quantile_fit(train_x, val_x, y_train, q, seed):
    xa, xb, cats = lgb_frame(train_x, val_x)
    model = LGBMRegressor(objective="quantile", alpha=q, n_estimators=350,
                          num_leaves=15, learning_rate=0.03, min_child_samples=35,
                          reg_lambda=4, verbosity=-1, n_jobs=4, random_state=seed)
    model.fit(xa, y_train, categorical_feature=cats)
    return np.maximum(0, model.predict(xb))


def experiment_hurdle_fold(fit, val, yfit, seed, grouped):
    xa = add_features(fit, ("age_price",)); xb = add_features(val, ("age_price",))
    xa, xb = add_relative_price(fit, val, xa, xb)
    mf = fit.price_firm.to_numpy() == 0
    mv = val.price_firm.to_numpy() == 0
    fit_ix = np.flatnonzero(mf); val_ix = np.flatnonzero(mv)
    # Calibrate P(Y=0) from inner out-of-fold probabilities only.
    inner = (list(GroupKFold(4).split(fit.iloc[fit_ix], groups=fit.iloc[fit_ix].seller_id))
             if grouped else list(KFold(4, shuffle=True, random_state=seed + 91).split(fit_ix)))
    p_oof = np.full(len(fit_ix), np.nan)
    for j, (ii, jj) in enumerate(inner):
        train_rows, held_rows = fit_ix[ii], fit_ix[jj]
        p_oof[jj] = classifier_fit(xa.iloc[train_rows], xa.iloc[held_rows],
                                   (yfit[train_rows] == 0).astype(int), seed + j + 1)
    calibrator = LogisticRegression(C=1000, solver="lbfgs", max_iter=1000)
    calibrator.fit(np.clip(p_oof, 1e-5, 1-1e-5).reshape(-1, 1), (yfit[fit_ix] == 0).astype(int))
    p_raw = classifier_fit(xa.iloc[fit_ix], xb.iloc[val_ix], (yfit[fit_ix] == 0).astype(int), seed)
    p0 = calibrator.predict_proba(np.clip(p_raw, 1e-5, 1-1e-5).reshape(-1, 1))[:, 1]
    positive = yfit[fit_ix] > 0
    quantiles = [0.05, 0.15, 0.25, 0.35, 0.45, 0.50]
    q_predictions = np.column_stack([
        lgb_quantile_fit(xa.iloc[fit_ix[positive]], xb.iloc[val_ix], yfit[fit_ix][positive], q, seed + k + 21)
        for k, q in enumerate(quantiles)
    ])
    q_predictions = np.maximum.accumulate(q_predictions, axis=1)
    q_star = np.clip((0.5 - p0) / np.maximum(1e-8, 1 - p0), 0, 0.5)
    conditional_median = np.array([np.interp(q, quantiles, row) for q, row in zip(q_star, q_predictions)])
    val_pred = np.zeros(len(val), dtype=float)
    val_pred[val_ix] = np.where(p0 >= 0.5, 0.0, conditional_median)
    brier = float(brier_score_loss((val.iloc[val_ix].discount.to_numpy() == 0).astype(int), p0))
    p0_rate = float(np.mean(p0))
    return val_pred, brier, p0_rate


def experiment_hurdle(train, y, name, seed, grouped):
    splits = splits_for(train, seed, grouped)
    pred = np.full(len(train), np.nan); briers=[]; pzero=[]
    for fold, (itr, iva) in enumerate(splits, 1):
        pred[iva], brier, pbar = experiment_hurdle_fold(train.iloc[itr], train.iloc[iva], y[itr], seed + fold, grouped)
        briers.append(brier); pzero.append(pbar)
        print(f"{name}: hurdle fold {fold}/5 complete", flush=True)
    result = protocol_result(name, y, pred, splits)
    result.update({"brier_mean": float(np.mean(briers)), "predicted_zero_probability_mean": float(np.mean(pzero))})
    return result


def price_aux_fit(fit, apply, seed):
    a, b = price_model_features(fit), price_model_features(apply)
    a, b, cats = lgb_frame(a, b)
    observed_y = np.log1p(fit.price_mad.to_numpy(dtype=float))
    model = LGBMRegressor(objective="regression_l1", n_estimators=350, num_leaves=20,
                          learning_rate=0.03, min_child_samples=35, reg_lambda=5,
                          verbosity=-1, n_jobs=4, random_state=seed)
    model.fit(a, observed_y, categorical_feature=cats)
    return model.predict(b), model


def crossfit_expected_price(fit, val, seed, grouped):
    inner = (list(GroupKFold(5).split(fit, groups=fit.seller_id)) if grouped
             else list(KFold(5, shuffle=True, random_state=seed + 37).split(fit)))
    fit_pred = np.full(len(fit), np.nan); val_preds=[]; aux_models=[]
    for j, (ia, ib) in enumerate(inner):
        yp, model = price_aux_fit(fit.iloc[ia], fit.iloc[ib], seed + j + 1)
        fit_pred[ib] = yp
        xv = price_model_features(val)
        cats = list(xv.select_dtypes(include=["object", "string", "category"]).columns)
        meta = model.booster_.pandas_categorical
        for col, lev in zip(cats, meta):
            vals = xv[col].astype("string"); levels = pd.Index(lev)
            xv[col] = pd.Categorical(vals.where(vals.isin(levels), pd.NA), categories=levels)
        val_preds.append(model.predict(xv)); aux_models.append(model)
    return fit_pred, np.mean(val_preds, axis=0)


def with_price_gap(fit, val, pfit, pval):
    a = add_features(fit, ("age_price",)); b = add_features(val, ("age_price",))
    a, b = add_relative_price(fit, val, a, b)
    actual_fit = np.log1p(fit.price_mad.to_numpy(dtype=float))
    actual_val = np.log1p(val.price_mad.to_numpy(dtype=float))
    a["expected_log_price_oof"] = pfit
    b["expected_log_price_oof"] = pval
    a["market_log_price_gap_oof"] = actual_fit - pfit
    b["market_log_price_gap_oof"] = actual_val - pval
    a["market_price_ratio_oof"] = np.exp(np.clip(actual_fit - pfit, -4, 4))
    b["market_price_ratio_oof"] = np.exp(np.clip(actual_val - pval, -4, 4))
    return a, b


def fit_hgb_from_frames(fit, val, yfit, seed):
    cats = list(fit.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in fit.columns if c not in cats]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    a, b = prep.fit_transform(fit), prep.transform(val)
    mask = fit.price_firm.to_numpy() == 0; apply_mask = val.price_firm.to_numpy() == 0
    cfg = dict(HGB_PARAMS); cfg["random_state"] = seed
    model = HistGradientBoostingRegressor(**cfg).fit(a[mask], yfit[mask])
    pred = np.zeros(len(val)); pred[apply_mask] = np.maximum(0, model.predict(b[apply_mask]))
    return pred


def experiment_market_price(train, y, name, seed, grouped):
    splits = splits_for(train, seed, grouped); pred=np.full(len(train),np.nan); price_maes=[]
    for fold,(itr,iva) in enumerate(splits,1):
        fit,val=train.iloc[itr],train.iloc[iva]
        pfit,pval=crossfit_expected_price(fit,val,seed+fold*100,grouped)
        xfit,xval=with_price_gap(fit,val,pfit,pval)
        pred[iva]=fit_hgb_from_frames(xfit,xval,y[itr],seed)
        price_maes.append(mean_absolute_error(np.log1p(val.price_mad),pval))
        print(f"{name}: price-gap fold {fold}/5 complete",flush=True)
    result=protocol_result(name,y,pred,splits)
    result["aux_log_price_mae_mean"]=float(np.mean(price_maes))
    return result


def experiment_splines(train,y,name,seed,grouped):
    splits=splits_for(train,seed,grouped); pred=np.full(len(train),np.nan)
    for fold,(itr,iva) in enumerate(splits,1):
        fit,val=train.iloc[itr],train.iloc[iva]
        xa=add_features(fit,("age_price",)); xb=add_features(val,("age_price",))
        xa,xb=add_relative_price(fit,val,xa,xb)
        cats=list(xa.select_dtypes(include=["object","string","category"]).columns)
        nums=[c for c in xa.columns if c not in cats]
        cont=[c for c in nums if xa[c].nunique(dropna=True)>10]
        discrete=[c for c in nums if c not in cont]
        numeric_spline=Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),
                                 ("spline",SplineTransformer(n_knots=4,degree=3,knots="quantile",extrapolation="linear")),
                                 ("scale",StandardScaler(with_mean=False))])
        cat_pipe=Pipeline([("impute",SimpleImputer(strategy="constant",fill_value="__MISSING__")),
                           ("ohe",OneHotEncoder(handle_unknown="ignore",min_frequency=20,sparse_output=True))])
        prep=ColumnTransformer([("splines",numeric_spline,cont),
                                ("discrete",SimpleImputer(strategy="median",add_indicator=True),discrete),
                                ("cat",cat_pipe,cats)],sparse_threshold=1)
        a,b=prep.fit_transform(xa),prep.transform(xb)
        mask=fit.price_firm.to_numpy()==0; vm=val.price_firm.to_numpy()==0
        model=QuantileRegressor(quantile=0.5,alpha=0.01,solver="highs")
        model.fit(a[mask],y[itr][mask])
        out=np.zeros(len(val)); out[vm]=np.maximum(0,model.predict(b[vm])); pred[iva]=out
        print(f"{name}: spline fold {fold}/5 complete",flush=True)
    return protocol_result(name,y,pred,splits)


def main():
    train=pd.read_csv(DATA/"train.csv"); y=train[TARGET].to_numpy(dtype=float)
    results=[]
    for name,seed,grouped in SEED_PROTOCOLS:
        splits=splits_for(train,seed,grouped)
        baseline=np.full(len(train),np.nan)
        for fold,(itr,iva) in enumerate(splits,1):
            baseline[iva]=fit_hgb_outer(train.iloc[itr],train.iloc[iva],y[itr],seed,"base")
        base_score=protocol_result(name,y,baseline,splits)
        record={"protocol":name,"baseline_price_firm_segmented":base_score,"experiments":[]}
        print(f"{name}: baseline {base_score['mae']:.5f}",flush=True)
        for label,func in [("seller_professionalism",experiment_professional),
                           ("hurdle_conditional_median",experiment_hurdle),
                           ("crossfit_expected_price_gap",experiment_market_price),
                           ("quantile_splines",experiment_splines)]:
            started=time.perf_counter()
            score=func(train,y,name,seed,grouped)
            score["hypothesis"]=label
            score["gain_vs_baseline"] = base_score["mae"]-score["mae"]
            score["seconds"] = round(time.perf_counter()-started,2)
            record["experiments"].append(score)
            print(f"{name}: {label} MAE={score['mae']:.5f} gain={score['gain_vs_baseline']:+.5f}",flush=True)
            out=ROOT/"models"/"four_hypotheses_results_20261213.json"
            out.write_text(json.dumps(results+[record],indent=2),encoding="utf-8")
        results.append(record)
        out=ROOT/"models"/"four_hypotheses_results_20261213.json"
        out.write_text(json.dumps(results,indent=2),encoding="utf-8")
        print(f"Saved results: {out.relative_to(ROOT)}",flush=True)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message=".*sklearn.utils.parallel.delayed.*")
        main()
