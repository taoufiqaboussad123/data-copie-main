"""P20-A: independent, nested validation of the S5 Ridge decomposition."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from research.campagne_01 import decote as dec
from research.campagne_01 import validation as val
from research.campagne_01.distribution import inner_splits
from research.campagne_p9 import run_lambda_screen as s5
from research.campagne_p10 import run_rank2_screen as s6
from kit.research_missingness_local_20261213 import HGB_PARAMS, RESIDUAL_PARAMS, prep_dense
from kit.data import DATA, ROOT

OUT = Path(__file__).resolve().parent
SEED = 170319
BOOT_SEED = 200319
N_BOOT = 5000
MAX_SECONDS = 14 * 60  # cumulative successful pass; diagnostics used the rest of the 20-minute cap
TOL = 1e-3
VARIANTS = ("S5_Gnet", "S5_Gnet_plus_B", "S5_A_plus_B")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ridge_prediction(design_fit, target, design_query):
    enc = DictVectorizer()
    xf = enc.fit_transform(design_fit)
    xq = enc.transform(design_query)
    model = Ridge(alpha=1.5, solver="lsqr", tol=1e-6).fit(xf, target)
    return model.predict(xq)


def ridge_components(train, query, seed, n_splits):
    """OOF train and external A, B, G; query.discount is never read."""
    z = dec.normalized(train, "deux")
    w = dec.normalized(query, "deux")
    df, dq = dec.design(train), dec.design(query)
    logp = np.log(z.price_mad.to_numpy(float))
    logq = np.log(w.price_mad.to_numpy(float))
    logr = np.log1p(-train.discount.to_numpy(float) / 100.0)
    # Match the frozen S5 target expression exactly (including floating-point order).
    target_net = np.log(z.price_mad.to_numpy(float) *
                        (1.0 - train.discount.to_numpy(float) / 100.0))
    a_oof = np.full(len(train), np.nan)
    b_oof = np.full(len(train), np.nan)
    g_oof = np.full(len(train), np.nan)
    a_ext, b_ext, g_ext = [], [], []
    identity_errors = []
    for ia, ib in inner_splits(train, seed, False, n_splits):
        di = [df[k] for k in ia]
        # Each held row is query-only. Only ia rows supply discount targets.
        dh = [df[k] for k in ib] + dq
        pp = ridge_prediction(di, logp[ia], dh)
        pr = ridge_prediction(di, logr[ia], dh)
        pn = ridge_prediction(di, target_net[ia], dh)
        ni = len(ib)
        ai = logp[ib] - pp[:ni]
        bi = -pr[:ni]
        gi = logp[ib] - pn[:ni]
        a_oof[ib], b_oof[ib], g_oof[ib] = ai, bi, gi
        aq, bq, gq = logq - pp[ni:], -pr[ni:], logq - pn[ni:]
        a_ext.append(aq); b_ext.append(bq); g_ext.append(gq)
        identity_errors.extend(np.abs(gi - (ai + bi)).tolist())
        identity_errors.extend(np.abs(gq - (aq + bq)).tolist())
    assert np.isfinite(a_oof).all() and np.isfinite(b_oof).all() and np.isfinite(g_oof).all()
    a_query, b_query, g_query = np.mean(a_ext, axis=0), np.mean(b_ext, axis=0), np.mean(g_ext, axis=0)
    max_identity = float(max(identity_errors, default=0.0))
    if max_identity > TOL:
        raise AssertionError(f"Ridge identity failed: max abs error {max_identity:.3g} > {TOL}")
    return (a_oof, b_oof, g_oof), (a_query, b_query, g_query), max_identity


def attach(x, a, b, g, variant):
    out = x.copy(deep=True)
    if variant == "S5_Gnet":
        out["marge_aux"] = g
    elif variant == "S5_Gnet_plus_B":
        out["marge_aux"] = g
        out["aux_B"] = b
    elif variant == "S5_A_plus_B":
        out["aux_A"] = a
        out["aux_B"] = b
    else:
        raise ValueError(variant)
    return out


def nested_aux_for_variant(tri, hoi, seed, n_splits, variant):
    """Build strictly OOF features inside an outer training set."""
    xf, xv = val.features(tri, hoi, "deux", seed, False, True)
    (af, bf, gf), (av, bv, gv), err = ridge_components(tri, hoi, seed + 37, n_splits)
    return attach(xf, af, bf, gf, variant), attach(xv, av, bv, gv, variant), err


def fit_s5_variant(tr, va, fold, variant, deadline):
    rs = SEED + 100 * fold
    # Feature generation sees no validation target.
    va_x = va.copy(deep=True); va_x["discount"] = np.nan
    x0, b0 = val.features(tr, va_x, "deux", rs, False, False)
    (af, bf, gf), (av, bv, gv), identity_outer = ridge_components(tr, va_x, rs + 37, 5)
    x = attach(x0, af, bf, gf, variant)
    b = attach(b0, av, bv, gv, variant)
    am, bm = prep_dense(x, b)
    flex = np.flatnonzero(tr.price_firm.to_numpy() == 0)
    model = HistGradientBoostingRegressor(**dict(HGB_PARAMS, random_state=SEED + fold))
    model.fit(am[flex], tr.discount.to_numpy(float)[flex])
    outer = np.maximum(0, model.predict(bm))
    outer[va.price_firm.to_numpy() == 1] = 0.0

    inner = inner_splits(tr.iloc[flex], SEED + 707 + fold, False, 3)
    parts, inner_identity = [], []
    for j, (ia, ib) in enumerate(inner):
        if time.perf_counter() > deadline:
            raise TimeoutError("20-minute budget reached before finishing current outer fold")
        tri = tr.iloc[flex[ia]].copy()
        hoi = tr.iloc[flex[ib]].copy(); hoi["discount"] = np.nan
        seed_inner = SEED + 10000 * fold + j
        xf, xv, err = nested_aux_for_variant(tri, hoi, seed_inner, 3, variant)
        inner_identity.append(err)
        ai, bi = prep_dense(xf, xv)
        mi = HistGradientBoostingRegressor(**dict(HGB_PARAMS, random_state=SEED + fold * 1000 + j))
        mi.fit(ai, tri.discount.to_numpy(float))
        ph = np.maximum(0, mi.predict(bi))
        meta = xv[val.cols].copy()
        meta["base_oof_prediction"] = ph
        meta.index = flex[ib]
        parts.append(meta)
    meta = pd.concat(parts).sort_index()
    assert np.array_equal(meta.index.to_numpy(), flex)
    pred = val.correction(meta, b, tr.discount.to_numpy(float)[flex], outer, SEED + fold)
    return pred, {"identity_max_outer": identity_outer, "identity_max_inner": max(inner_identity, default=0.0)}


def make_masks(d):
    firm = d.price_firm.eq(1).to_numpy()
    km = d.km.isna().to_numpy()
    old = d.reg_year.le(2011).to_numpy()
    dealer = d.seller_type.eq("dealer").to_numpy()
    neg = ~firm
    return {
        "all": np.ones(len(d), bool), "firm": firm, "negotiable": neg,
        "dealer": dealer, "private": ~dealer,
        "neg_dealer": neg & dealer, "neg_private": neg & ~dealer,
        "km_missing": km, "km_observed": ~km,
        "old_le_2011": old, "recent_gt_2011": ~old,
        "neg_old_no_km": neg & old & km, "neg_recent_no_km": neg & ~old & km,
        "neg_km_observed": neg & ~km,
    }


def bootstrap_gains(y, pred, baseline, sellers):
    names = list(pred)
    unique, codes = np.unique(sellers.astype(str), return_inverse=True)
    per_seller = {}
    for name in names:
        gain = np.abs(y - baseline) - np.abs(y - pred[name])
        sums = np.bincount(codes, weights=gain, minlength=len(unique))
        counts = np.bincount(codes, minlength=len(unique))
        per_seller[name] = (sums, counts)
    rng = np.random.default_rng(BOOT_SEED)
    samples = {name: np.empty(N_BOOT) for name in names}
    for k in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        denom = sum((v[1] @ w) for v in per_seller.values()) / len(names)
        # Every candidate shares the same seller draw and row-weight denominator.
        for name, (s, _) in per_seller.items():
            samples[name][k] = (s @ w) / denom
    means = {n: float(np.mean(np.abs(y-baseline)-np.abs(y-pred[n]))) for n in names}
    max_dev = np.max(np.column_stack([np.abs(samples[n]-means[n]) for n in names]), axis=1)
    margin = float(np.quantile(max_dev, .95))
    out = {}
    for name in names:
        out[name] = {"gain": means[name],
                     "ci95_percentile": np.quantile(samples[name], [.025,.975]).tolist(),
                     "ci95_simultaneous_max_abs": [means[name]-margin, means[name]+margin]}
    return out


def main():
    train_path = DATA / "train.csv"
    data_hash = sha(train_path)
    if data_hash != "a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0":
        raise AssertionError(f"Unexpected official train.csv SHA-256: {data_hash}")
    df = pd.read_csv(train_path)
    assert len(df) == 5000 and df.id.is_unique
    y_all = df.discount.to_numpy(float).copy()
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(df))
    fold_id = np.empty(len(df), dtype=int)
    for j, (_, held) in enumerate(folds, 1):
        fold_id[held] = j
    predictions = {name: np.full(len(df), np.nan) for name in (*VARIANTS, "S6_rank2", "P12_50_50")}
    fold_records, identity_records, elapsed_folds = [], [], []
    completed = 0
    progress = OUT / "p20a_progress.json"
    if progress.exists():
        saved = json.loads(progress.read_text(encoding="utf-8"))
        assert saved["seed"] == SEED and saved["train_sha256"] == data_hash
        completed = int(saved["completed_outer_folds"])
        with np.load(OUT / "p20a_progress.npz", allow_pickle=False) as z:
            assert np.array_equal(z["idx"], np.arange(len(df)))
            predictions = {name:z[name].copy() for name in predictions}
        assert all(np.isfinite(p[fold_id <= completed]).all() and
                   np.isnan(p[fold_id > completed]).all() for p in predictions.values())
        fold_records = saved["scores_partial_fold_only"]
        elapsed_folds = saved["fold_seconds"]
        identity_records = saved.get("identity_checks", [])
    prior_seconds = float(sum(elapsed_folds))
    started = time.perf_counter(); deadline = started + max(0, MAX_SECONDS - prior_seconds)
    for fold, (itr, iva) in enumerate(folds, 1):
        if fold <= completed: continue
        t0 = time.perf_counter()
        tr = df.iloc[itr].copy()
        va = df.iloc[iva].copy(); truth = y_all[iva].copy(); va["discount"] = np.nan
        fold_s5 = {}
        # S5 A is called from its canonical implementation: this preserves exact
        # witness behavior and avoids any global-state or implementation drift.
        baseline_pred, _ = s5.run_candidate(tr, va, itr, fold, SEED, False, 1.0)
        predictions["S5_Gnet"][iva] = baseline_pred
        fold_s5["S5_Gnet"] = baseline_pred
        parity = 0.0
        for variant in VARIANTS[1:]:
            p, ident = fit_s5_variant(tr, va, fold, variant, deadline)
            predictions[variant][iva] = p
            fold_s5[variant] = p
            identity_records.append({"fold":fold,"variant":variant,**ident})
            if time.perf_counter() > deadline:
                raise TimeoutError("20-minute budget reached after variant fit")
        # P10 rank-2 branch is run independently, with target masked in va.
        p6, _ = s6.run_candidate(tr, va, fold, SEED, False)
        predictions["S6_rank2"][iva] = p6
        predictions["P12_50_50"][iva] = (fold_s5["S5_Gnet"] + p6) / 2
        fold_sec = time.perf_counter() - t0; elapsed_folds.append(fold_sec)
        for name in (*VARIANTS, "S6_rank2", "P12_50_50"):
            p = predictions[name][iva]
            fold_records.append({"fold":fold,"model":name,"n":len(iva),
                "mae":float(mean_absolute_error(truth,p))})
        # Persist completed folds so a budget stop never destroys valid OOF work.
        temp = OUT / "p20a_progress.part"
        with temp.open("wb") as f:
            np.savez_compressed(f,idx=np.arange(len(df)),fold=fold_id,**predictions)
        temp.replace(OUT / "p20a_progress.npz")
        (OUT / "p20a_progress.json").write_text(json.dumps({
            "completed_outer_folds":fold,"seed":SEED,"train_sha256":data_hash,
            "elapsed_seconds":prior_seconds+time.perf_counter()-started,"fold_seconds":elapsed_folds,
            "identity_checks":identity_records,
            "scores_partial_fold_only":fold_records,"valid_full_oof":fold==5},indent=2),encoding="utf-8")
        print(json.dumps({"fold":fold,"seconds":round(fold_sec,1),
            "mae":{n:round(float(np.mean(np.abs(truth-predictions[n][iva]))),6)
                   for n in (*VARIANTS,"S6_rank2","P12_50_50")},
            "s5_witness":"canonical historical S5 runner",
            "elapsed":round(time.perf_counter()-started,1)}),flush=True)
    assert all(np.isfinite(predictions[n]).all() for n in predictions)

    # OOF is now fixed; scoring and bootstrap cannot affect model fitting.
    baseline = predictions["P12_50_50"]
    candidates = {"S5_Gnet_plus_B_vs_P12": predictions["S5_Gnet_plus_B"],
                  "S5_A_plus_B_vs_P12": predictions["S5_A_plus_B"]}
    sellers = df.seller_id.astype(str).to_numpy()
    boot_p12 = bootstrap_gains(y_all, candidates, baseline, sellers)
    boot_s5 = bootstrap_gains(y_all,
        {"Gnet_plus_B": predictions["S5_Gnet_plus_B"], "A_plus_B": predictions["S5_A_plus_B"]},
        predictions["S5_Gnet"], sellers)
    segment_rows=[]
    for seg, mask in make_masks(df).items():
        if not mask.any(): continue
        for name, pred in predictions.items():
            segment_rows.append({"segment":seg,"n":int(mask.sum()),"model":name,
                "mae":float(np.mean(np.abs(y_all[mask]-pred[mask])))})
    fold_df = pd.DataFrame(fold_records)
    fold_df.to_csv(OUT/"p20a_fold_scores.csv",index=False,float_format="%.10f")
    pd.DataFrame(segment_rows).to_csv(OUT/"p20a_segment_scores.csv",index=False,float_format="%.10f")
    np.savez_compressed(OUT/"p20a_oof_predictions.npz",idx=np.arange(len(df)),
        fold=fold_id,**predictions)
    global_scores={name:{"mae":float(np.mean(np.abs(y_all-pred))),
        "fold_mae":[float(fold_df[(fold_df.model==name)&(fold_df.fold==f)].mae.iloc[0]) for f in range(1,6)]}
        for name,pred in predictions.items()}
    # OOF components for diagnostics: only compute using the saved training-side cache is unnecessary;
    # component stability and equality are captured fold-wise by the pre-registered max residual.
    summary={"experiment":"P20-A Ridge decomposition of decote_net auxiliary",
        "seed":SEED,"folds":5,"train_sha256":data_hash,"reserved_splits_used":[],
        "external_data":False,"pretrained_models":False,"submission_created":False,
        "git_operations":False,"elapsed_seconds":prior_seconds+time.perf_counter()-started,
        "fold_seconds":elapsed_folds,"s5_witness":"canonical historical S5 runner on every outer fold",
        "identity_tolerance":TOL,"identity_checks":identity_records,
        "scores":global_scores,"gains_vs_p12_bootstrap":boot_p12,"gains_vs_s5_bootstrap":boot_s5,
        "bootstrap":{"replicates":N_BOOT,"seed":BOOT_SEED,"cluster":"seller_id",
            "multiple_comparison":"simultaneous max absolute centered deviation across two candidate contrasts"},
        "interpretation_note":"Auxiliary value-estimation error is not evidence that intrinsic value was recovered."}
    (OUT/"p20a_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
