"""New family experiments: privileged-message distillation, tabular MLP, pooling.

No pretrained weights or external data. All outer folds match the retained model.
"""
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
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from kit.data import DATA, ROOT, TARGET
from kit.research_advanced_candidates import price_gap_fold, hgb_fit
from kit.research_features import HGB_PARAMS
from kit.research_four_hypotheses import protocol_result, splits_for

PROTOCOLS = [("KFold_42", 42, False), ("KFold_2025", 2025, False), ("GroupKFold_seller", 2026, True)]
RESIDUAL_PARAMS = dict(loss="quantile", quantile=0.5, max_iter=120, max_leaf_nodes=7,
                       min_samples_leaf=45, learning_rate=0.04, l2_regularization=8,
                       early_stopping=False)
DISTILL_ALPHAS = [0.25, 0.5, 1.0]


def dense_preprocess(xfit, xapply, min_frequency=10):
    cats = list(xfit.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in xfit.columns if c not in cats]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency, sparse_output=False), cats),
    ], sparse_threshold=0)
    return prep.fit_transform(xfit), prep.transform(xapply)


def student_preprocess(xfit, xval):
    cats = list(xfit.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in xfit.columns if c not in cats]
    prep = ColumnTransformer([
        ("num", PipelineNum(), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), cats),
    ], sparse_threshold=0)
    return prep.fit_transform(xfit), prep.transform(xval)


def PipelineNum():
    from sklearn.pipeline import Pipeline
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("scale", StandardScaler())])


def fit_mlp(a, target, seed):
    # Compact, regularized net for n=5k: low width, L2 penalty and early stopping.
    model = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                         alpha=0.03, batch_size=64, learning_rate_init=0.0007,
                         max_iter=240, early_stopping=True, validation_fraction=0.15,
                         n_iter_no_change=18, random_state=seed, tol=1e-4)
    with threadpool_limits(limits=4):
        model.fit(a, target)
    return model


def add_teacher_message(x, raw_fit, fit_rows):
    z = x.copy()
    msg = raw_fit.n_messages.to_numpy(float)[fit_rows]
    z["teacher_n_messages"] = msg
    z["teacher_n_messages_missing"] = pd.isna(msg).astype("int8")
    return z


def corrected_predictions(xfit, xval, val, yfit, seed, base, inner_residuals):
    rows = np.flatnonzero(np.isfinite(inner_residuals))
    residual = yfit[rows] - inner_residuals[rows]
    cols = [c for c in ["market_log_price_gap_oof", "vehicle_age", "log_km", "price_mad", "reg_year", "km"] if c in xfit]
    a = xfit.iloc[rows][cols].copy(); b = xval[cols].copy()
    a["base_oof_prediction"] = inner_residuals[rows]
    b["base_oof_prediction"] = base
    model = HistGradientBoostingRegressor(**RESIDUAL_PARAMS, random_state=seed).fit(a, residual)
    pred = base.copy()
    mask = val.price_firm.to_numpy() == 0
    pred[mask] = np.maximum(0, base[mask] + model.predict(b.loc[mask]))
    return pred, residual, rows


def group_partial_pooling(fit, val, yfit, base, residual, rows, key_kind):
    def key_frame(df):
        old = df.reg_year.to_numpy() <= 2011
        missing = df.km.isna().to_numpy()
        if key_kind == "age_x_km_missing":
            return np.where(old, "old", "recent") + np.where(missing, "_kmNA", "_kmOK")
        # Completeness score over observed modeling inputs, excluding identifiers,
        # target and the unavailable-at-inference messages field.
        obs = df.drop(columns=["id", TARGET, "n_messages"], errors="ignore")
        count = obs.isna().sum(axis=1).to_numpy()
        return np.where(count == 0, "complete", np.where(count == 1, "one_missing",
                      np.where(count == 2, "two_missing", "three_plus_missing")))
    keys_fit = key_frame(fit)
    keys_val = key_frame(val)
    global_med = float(np.median(residual))
    df = pd.DataFrame({"key": keys_fit[rows], "resid": residual})
    med = df.groupby("key").resid.median()
    cnt = df.groupby("key").resid.size()
    pred = base.copy()
    flex = val.price_firm.to_numpy() == 0
    correction = np.full(len(val), global_med, dtype=float)
    # Predeclared shrinkage strength avoids selecting a fragile per-group offset.
    lam = 100.0
    for i, k in enumerate(keys_val):
        if k in med.index:
            w = cnt[k] / (cnt[k] + lam)
            correction[i] = global_med + w * (med[k] - global_med)
    pred[flex] = np.maximum(0, base[flex] + correction[flex])
    return pred


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(float)
    names = ["reference_current_oof_residual_candidate", "pooled_old_recent_x_missingkm",
             "pooled_listing_completeness_residual", "mlp_direct"] + [f"mlp_distilled_alpha_{a:g}" for a in DISTILL_ALPHAS]
    all_oof, records = {}, []
    for pname, seed, grouped in PROTOCOLS:
        splits = splits_for(train, seed, grouped)
        oof = {n: np.full(len(train), np.nan) for n in names}
        mlp_iterations = []
        start = time.perf_counter()
        for fold, (itr, iva) in enumerate(splits, 1):
            fit, val = train.iloc[itr].copy(), train.iloc[iva].copy()
            xfit, xval, _, _ = price_gap_fold(fit, val, seed + fold * 100, grouped)
            aa, bb = dense_preprocess(xfit, xval)
            base = hgb_fit(aa, bb, xfit, val, y[itr], seed + fold, "percentage")

            flex_rows = np.flatnonzero(fit.price_firm.to_numpy() == 0)
            inner = (list(GroupKFold(3).split(flex_rows, groups=fit.iloc[flex_rows].seller_id)) if grouped
                     else list(KFold(3, shuffle=True, random_state=seed + 707 + fold).split(flex_rows)))
            teacher_oof = np.full(len(fit), np.nan)
            base_oof = np.full(len(fit), np.nan)
            for j, (ia, ib) in enumerate(inner):
                tri, hoi = flex_rows[ia], flex_rows[ib]
                cfg = dict(HGB_PARAMS); cfg["random_state"] = seed + fold * 1000 + j
                base_inner = HistGradientBoostingRegressor(**cfg).fit(aa[tri], y[itr][tri])
                base_oof[hoi] = np.maximum(0, base_inner.predict(aa[hoi]))

                xt = add_teacher_message(xfit.iloc[tri], fit, tri)
                xh = add_teacher_message(xfit.iloc[hoi], fit, hoi)
                at, ah = dense_preprocess(xt, xh)
                teacher = HistGradientBoostingRegressor(**cfg).fit(at, y[itr][tri])
                teacher_oof[hoi] = np.maximum(0, teacher.predict(ah))

            corrected, residual, resid_rows = corrected_predictions(xfit, xval, val, y[itr], seed + fold, base, base_oof)
            oof["reference_current_oof_residual_candidate"][iva] = corrected
            oof["pooled_old_recent_x_missingkm"][iva] = group_partial_pooling(
                fit, val, y[itr], base, residual, resid_rows, "age_x_km_missing")
            oof["pooled_listing_completeness_residual"][iva] = group_partial_pooling(
                fit, val, y[itr], base, residual, resid_rows, "completeness")

            xs_fit, xs_val = student_preprocess(xfit, xval)
            mask = fit.price_firm.to_numpy() == 0
            vm = val.price_firm.to_numpy() == 0
            direct = fit_mlp(xs_fit[mask], y[itr][mask], seed + fold)
            pred = np.zeros(len(val), dtype=float)
            pred[vm] = np.maximum(0, direct.predict(xs_val[vm]))
            oof["mlp_direct"][iva] = pred
            mlp_iterations.append(int(direct.n_iter_))
            soft = np.zeros(len(fit), dtype=float)
            soft[mask] = teacher_oof[mask]
            for alpha in DISTILL_ALPHAS:
                target_soft = (1-alpha)*y[itr][mask] + alpha*soft[mask]
                student = fit_mlp(xs_fit[mask], target_soft, seed + fold + int(alpha*100))
                pp = np.zeros(len(val), dtype=float)
                pp[vm] = np.maximum(0, student.predict(xs_val[vm]))
                oof[f"mlp_distilled_alpha_{alpha:g}"][iva] = pp
            print(f"{pname}: family experiment fold {fold}/5 complete", flush=True)

        model_scores = {}
        for name, pred in oof.items():
            fold_mae = [mean_absolute_error(y[v], pred[v]) for _, v in splits]
            # residual correlation is calculated only on flexible-price rows
            m = train.price_firm.to_numpy() == 0
            err_ref = y[m] - oof["reference_current_oof_residual_candidate"][m]
            err = y[m] - pred[m]
            model_scores[name] = {"mae": float(mean_absolute_error(y, pred)),
                                  "fold_mae": np.round(fold_mae, 4).tolist(),
                                  "fold_std": float(np.std(fold_mae, ddof=1)),
                                  "error_correlation_with_reference": float(np.corrcoef(err_ref, err)[0,1])}
        record = {"protocol": pname, "models": model_scores,
                  "mlp_iterations_by_outer_fold": mlp_iterations,
                  "seconds": round(time.perf_counter()-start,2)}
        records.append(record); all_oof[pname] = oof
        out = ROOT / "models" / "family_diversification_results_20261213.json"
        out.write_text(json.dumps({"protocol_results": records}, indent=2), encoding="utf-8")
        print(json.dumps(record, indent=2), flush=True)

    # Select one cross-family blend and its weight on KFold 42 only; confirm fixed.
    choices = []
    ref42 = all_oof["KFold_42"]["reference_current_oof_residual_candidate"]
    for candidate in names:
        if candidate == "reference_current_oof_residual_candidate": continue
        for weight in [0.1, 0.2, 0.35, 0.5]:
            mix = (1-weight)*ref42 + weight*all_oof["KFold_42"][candidate]
            choices.append((mean_absolute_error(y,mix),candidate,weight))
    _, selected, weight = min(choices)
    confirmations = []
    for pname, seed, grouped in PROTOCOLS:
        mix = ((1-weight)*all_oof[pname]["reference_current_oof_residual_candidate"] +
               weight*all_oof[pname][selected])
        confirmations.append({"protocol": pname, "other_model": selected, "other_weight_selected_on_KFold42": weight,
                              **protocol_result(pname,y,mix,splits_for(train,seed,grouped))})
    out = ROOT / "models" / "family_diversification_results_20261213.json"
    result = json.loads(out.read_text(encoding="utf-8"))
    result["family_blend_selected_on_KFold42"] = {"model":selected,"weight":weight,"confirmations":confirmations}
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Selected fixed blend:", json.dumps(result["family_blend_selected_on_KFold42"], indent=2), flush=True)
    print("Saved models/family_diversification_results_20261213.json", flush=True)


if __name__ == "__main__":
    main()
