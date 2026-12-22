"""P15 quick screen: abstaining action policy on archived P12 OOF predictions.

This is explicitly a screening analysis, not a strictly nested confirmation:
the policy is cross-fitted by the P12 outer folds, but archived base OOF fits
may have trained on targets from other policy folds. No reserved fold is used.
"""
from __future__ import annotations
import json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "run_oof_screen_20261214"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 947123
ACTIONS = np.array([0., -3., 3., -7., 7.])
BOOTSTRAPS = 600
NUM = ["base_prediction", "log_price", "price_gap", "reg_year", "km_missing",
       "version_missing", "desc_missing", "photos_missing", "engine_missing",
       "photos_relative", "description_relative", "title_length", "post_month",
       "ad_weekday", "ad_hour", "seller_since_log", "seller_n_ads_log", "price_firm",
       "phone_verified"]
CAT = ["seller_type"]


def build_features(raw, prediction, log_net, medians=None, type_medians=None):
    d = raw.copy()
    f = pd.DataFrame(index=d.index)
    price = pd.to_numeric(d.price_mad, errors="coerce").to_numpy(float)
    price = np.where(price < 1000, price * 1000, price)
    log_price = np.log(np.maximum(price, 1.))
    f["base_prediction"] = prediction
    f["log_price"] = log_price
    f["price_gap"] = log_price - log_net
    f["reg_year"] = pd.to_numeric(d.reg_year, errors="coerce")
    for name, col in [("km_missing", "km"), ("version_missing", "version"),
                      ("desc_missing", "desc_length"), ("photos_missing", "n_photos"),
                      ("engine_missing", "engine_l")]:
        f[name] = d[col].isna().astype(float)
    f["title_length"] = pd.to_numeric(d.title_length, errors="coerce")
    f["post_month"] = pd.to_numeric(d.post_month, errors="coerce")
    f["ad_weekday"] = pd.to_numeric(d.ad_weekday, errors="coerce")
    f["ad_hour"] = pd.to_numeric(d.ad_hour, errors="coerce")
    f["seller_since_log"] = np.log1p(pd.to_numeric(d.seller_since_months, errors="coerce").clip(lower=0))
    f["seller_n_ads_log"] = np.log1p(pd.to_numeric(d.seller_n_ads, errors="coerce").clip(lower=0))
    f["phone_verified"] = pd.to_numeric(d.phone_verified, errors="coerce")
    f["seller_type"] = d.seller_type.astype("string").fillna("__MISSING__")
    f["price_firm"] = pd.to_numeric(d.price_firm, errors="coerce")
    f["log_photos"] = np.log1p(pd.to_numeric(d.n_photos, errors="coerce").fillna(0).clip(lower=0))
    f["log_desc"] = np.log1p(pd.to_numeric(d.desc_length, errors="coerce").fillna(0).clip(lower=0))
    cohort = (np.floor(f.reg_year / 5) * 5).fillna(-1).astype(int).astype(str)
    f["cohort"] = f.seller_type.astype(str) + "|" + cohort
    if medians is None:
        medians = f.groupby("cohort")[["log_photos", "log_desc"]].median()
        type_medians = f.groupby("seller_type")[["log_photos", "log_desc"]].median()
    for col, target in [("log_photos", "photos_relative"), ("log_desc", "description_relative")]:
        fallback = f.seller_type.map(type_medians[col]).fillna(float(type_medians[col].median()))
        center = f.cohort.map(medians[col]).fillna(fallback)
        f[target] = f[col] - center
    return f, medians, type_medians


def gain_matrix(y, base):
    pred = np.clip(base[:, None] + ACTIONS[None, :], 0., 100.)
    return np.abs(y[:, None] - base[:, None]) - np.abs(y[:, None] - pred)


def clustered_lower_bound(gains, sellers, action_col, seed, alpha):
    g = gains[:, action_col]
    codes, levels = pd.factorize(pd.Series(sellers).astype(str), sort=False)
    sums = np.bincount(codes, weights=g)
    counts = np.bincount(codes)
    if len(levels) < 2: return float(np.mean(g)), float(np.mean(g))
    rng = np.random.default_rng(seed)
    reps = np.empty(BOOTSTRAPS)
    for start in range(0, BOOTSTRAPS, 100):
        draw = rng.integers(0, len(levels), size=(min(100, BOOTSTRAPS-start), len(levels)))
        den = counts[draw].sum(axis=1)
        reps[start:start+len(draw)] = sums[draw].sum(axis=1) / den
    return float(np.mean(g)), float(np.quantile(reps, alpha))


def choose_actions(gains, sellers, leaves, seed):
    leaves = np.asarray(leaves)
    action_map = {}
    nleaves = len(np.unique(leaves))
    for leaf in np.unique(leaves):
        mask = leaves == leaf
        selected = 0
        best_mean = 0.
        for j in range(1, len(ACTIONS)):
            mean_gain, low = clustered_lower_bound(gains[mask], np.asarray(sellers)[mask],
                                                    j, seed + int(leaf)*31 + j,
                                                    .05 / max(4 * nleaves, 1))
            if low > 0 and mean_gain > best_mean:
                best_mean, selected = mean_gain, j
        action_map[int(leaf)] = int(selected)
    return action_map


def fit_policy(xstruct, ystruct, mstruct, sstruct, xcal, ycal, mcal, scal, seed):
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUM),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=15,
                                                     sparse_output=False))]), CAT),
    ], sparse_threshold=0)
    xs = prep.fit_transform(xstruct).astype(float)
    xc = prep.transform(xcal).astype(float)
    gs = gain_matrix(ystruct, mstruct)
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=150,
                                 random_state=seed, criterion="squared_error")
    tree.fit(xs, gs)
    leaves_cal = tree.apply(xc)
    gcal = gain_matrix(ycal, mcal)
    leaf_map = choose_actions(gcal, scal, leaves_cal, seed + 503)
    # Internal best constant action is estimated on the same independent
    # calibration half; the outer validation fold remains untouched.
    constant_map = choose_actions(gcal, scal, np.zeros(len(ycal), dtype=int), seed + 907)
    return prep, tree, leaf_map, constant_map


def main():
    t0 = time.perf_counter()
    train = pd.read_csv(ROOT / "data/train.csv")
    y = train.discount.to_numpy(float)
    p9 = np.load(ROOT / "research/campagne_p9/lambda12_oof_predictions.npz")
    p10 = np.load(ROOT / "research/campagne_p10/rank2_full_oof_predictions.npz")
    idx9, idx10 = p9["idx"], p10["idx"]
    order9, order10 = np.argsort(idx9), np.argsort(idx10)
    assert np.array_equal(idx9[order9], np.arange(len(y)))
    assert np.array_equal(idx10[order10], np.arange(len(y)))
    fold9 = p9["fold"][order9]
    fold10 = p10["fold"][order10]
    assert np.array_equal(fold9, fold10)
    s5 = p9["lambda1"][order9]
    s6 = p10["rank2"][order10]
    base = .5 * (s5 + s6)
    log_net = p10["log_net_rank2"][order10]
    assert np.isfinite(np.c_[y, base, log_net]).all()
    assert np.all(base[train.price_firm.to_numpy() == 1] == 0)
    fold_index = np.zeros(len(y), dtype=int)
    splits = list(KFold(5, shuffle=True, random_state=SEED).split(train))
    for j, (_, hold) in enumerate(splits, 1): fold_index[hold] = j
    assert np.array_equal(fold_index, fold9)

    pred_policy = np.full(len(y), np.nan)
    pred_constant = np.full(len(y), np.nan)
    action_chosen = np.zeros(len(y), dtype=int)
    segment_rows = []
    fold_rows = []
    for fold, (itr, iva) in enumerate(splits, 1):
        tr = train.iloc[itr].copy(); va = train.iloc[iva].copy()
        ftr, med, typ = build_features(tr, base[itr], log_net[itr])
        fva, _, _ = build_features(va, base[iva], log_net[iva], med, typ)
        # Split by whole sellers so their ads cannot occur in both policy halves.
        gs = GroupShuffleSplit(n_splits=1, test_size=.5, random_state=SEED + fold)
        ia, ic = next(gs.split(ftr, groups=tr.seller_id.astype(str)))
        prep, tree, leaf_map, constant_map = fit_policy(
            ftr.iloc[ia], y[itr][ia], base[itr][ia], tr.seller_id.to_numpy()[ia],
            ftr.iloc[ic], y[itr][ic], base[itr][ic], tr.seller_id.to_numpy()[ic],
            SEED + fold)
        xv = prep.transform(fva).astype(float)
        leaf = tree.apply(xv)
        chosen = np.array([leaf_map.get(int(k), 0) for k in leaf], dtype=int)
        const_action = int(constant_map.get(0, 0))
        pred_policy[iva] = np.clip(base[iva] + ACTIONS[chosen], 0., 100.)
        pred_constant[iva] = np.clip(base[iva] + ACTIONS[const_action], 0., 100.)
        action_chosen[iva] = chosen
        gains_val = gain_matrix(y[iva], base[iva])
        actual_gain = gains_val[np.arange(len(iva)), chosen]
        fold_rows.append({"fold": fold, "n": len(iva), "P12_MAE": float(np.mean(np.abs(y[iva]-base[iva]))),
                          "tree_MAE": float(np.mean(np.abs(y[iva]-pred_policy[iva]))),
                          "constant_action": float(ACTIONS[const_action]),
                          "constant_MAE": float(np.mean(np.abs(y[iva]-pred_constant[iva]))),
                          "tree_gain": float(np.mean(actual_gain)),
                          "coverage": float(np.mean(chosen != 0)),
                          "false_correction_share": float(np.mean(actual_gain[chosen != 0] < 0)) if np.any(chosen != 0) else 0.})
        masks = {
            "all": np.ones(len(iva), bool),
            "negotiable": va.price_firm.eq(0).to_numpy(),
            "firm": va.price_firm.eq(1).to_numpy(),
            "negotiable_dealer": (va.price_firm.eq(0)&va.seller_type.eq("dealer")).to_numpy(),
            "negotiable_private": (va.price_firm.eq(0)&va.seller_type.eq("private")).to_numpy(),
            "km_missing": va.km.isna().to_numpy(),
            "old_2011_or_earlier": pd.to_numeric(va.reg_year,errors="coerce").le(2011).to_numpy(),
            "discount_ge15_diagnostic": y[iva] >= 15,
        }
        for name, mask in masks.items():
            if not mask.any(): continue
            segment_rows.append({"fold": fold,"segment":name,"n":int(mask.sum()),
                "P12_MAE":float(np.mean(np.abs(y[iva][mask]-base[iva][mask]))),
                "tree_MAE":float(np.mean(np.abs(y[iva][mask]-pred_policy[iva][mask]))),
                "constant_MAE":float(np.mean(np.abs(y[iva][mask]-pred_constant[iva][mask]))),
                "coverage":float(np.mean(chosen[mask]!=0)),
                "false_correction_share":float(np.mean(actual_gain[mask][chosen[mask]!=0]<0)) if np.any(chosen[mask]!=0) else 0.})
        print(f"P15 quick screen fold {fold}/5 complete", flush=True)

    absolute = np.abs(y-base)
    policy_loss = np.abs(y-pred_policy)
    constant_loss = np.abs(y-pred_constant)
    seller = train.seller_id.astype(str).to_numpy()
    codes, levels = pd.factorize(seller, sort=False)
    base_sum = np.bincount(codes, weights=absolute)
    policy_sum = np.bincount(codes, weights=policy_loss)
    const_sum = np.bincount(codes, weights=constant_loss)
    count = np.bincount(codes)
    rng = np.random.default_rng(SEED + 1500)
    reps = np.empty(5000)
    for start in range(0, len(reps), 100):
        draw = rng.integers(0, len(levels), size=(min(100,len(reps)-start),len(levels)))
        den = count[draw].sum(axis=1)
        reps[start:start+len(draw)] = (base_sum[draw].sum(axis=1)-policy_sum[draw].sum(axis=1))/den
    top5 = train.seller_id.value_counts().head(5).index.astype(str)
    keep = ~train.seller_id.astype(str).isin(top5).to_numpy()
    result = {
        "status":"screen_only_not_strictly_nested",
        "baseline":"P12 OOF 50/50 = mean(P9 lambda1, P10 rank2)",
        "seed":SEED,"folds":5,"actions":ACTIONS.tolist(),"tree_depth":2,
        "min_samples_leaf":150,"group_split":"GroupShuffleSplit by seller, 50/50 inside each outer training fold",
        "bootstrap_seller_draws":5000,
        "P12_MAE":float(absolute.mean()),"tree_policy_MAE":float(policy_loss.mean()),
        "constant_policy_MAE":float(constant_loss.mean()),
        "tree_gain_vs_P12":float(absolute.mean()-policy_loss.mean()),
        "tree_gain_bootstrap_95":[float(v) for v in np.quantile(reps,[.025,.975])],
        "tree_bootstrap_fraction_gain_positive":float(np.mean(reps>0)),
        "tree_gain_without_top5_sellers":float(absolute[keep].mean()-policy_loss[keep].mean()),
        "constant_gain_vs_P12":float(absolute.mean()-constant_loss.mean()),
        "coverage":float(np.mean(action_chosen!=0)),
        "false_correction_share":float(np.mean((absolute-policy_loss)[action_chosen!=0]<0)) if np.any(action_chosen!=0) else 0.,
        "runtime_seconds":time.perf_counter()-t0,
        "reserved_splits_used":[],"external_data":False,"n_messages_used":False,
        "pretrained_model_used":False,"submission_created":False,
        "limitations":["P12 OOF base predictions are not nested inside the policy outer folds; this is a screening result only.",
                       "Do not interpret this screen as confirmation; rebuild the base predictions within outer folds if promising."]}
    (OUT/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    pd.DataFrame(fold_rows).to_csv(OUT/"fold_scores.csv",index=False,float_format="%.8f")
    pd.DataFrame(segment_rows).to_csv(OUT/"segment_scores.csv",index=False,float_format="%.8f")
    np.savez_compressed(OUT/"policy_oof_predictions.npz",idx=np.arange(len(y)),fold=fold_index,
                        baseline=base,tree_policy=pred_policy,constant_policy=pred_constant,action_index=action_chosen)
    print(json.dumps(result,indent=2),flush=True)
    print(pd.DataFrame(fold_rows).to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
