"""P14: conditionnel probabiliste à un ou deux régimes de remise.

Écran gelé sur les plis 1 et 2 de P12 (KFold 947123). Seules les données
officielles sont lues. Les variables de prix de marché sont reconstruites dans
chaque pli par le helper validé de decote_net; les prédictions P12 archivées
ne servent qu'au comparateur, jamais de caractéristiques d'apprentissage.
"""
from __future__ import annotations
import json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from research.campagne_01 import validation as val

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get(
    "NHXDS_P14_OUTPUT_DIR",
    Path(__file__).resolve().parent / "run_final_explicit_atoms_20261214"))
OUT.mkdir(parents=True, exist_ok=True)
SEED = 947123
MAXITER = 250
FLOOR = 0.35
EPS_BIN = 0.05

NUM = ["market_gap", "log_price", "reg_year", "log_km", "km_missing",
       "log_engine", "fiscal_power", "seller_n_ads_log", "seller_since_log",
       "photos_relative", "description_relative", "title_length",
       "phone_verified", "price_firm"]
CAT = ["seller_type", "make", "fuel"]
GATE_NUM = ["photos_relative", "description_relative", "km_missing",
            "seller_n_ads_log", "seller_since_log", "price_firm", "reg_year",
            "phone_verified"]


def add_features(raw: pd.DataFrame, economical: pd.DataFrame,
                 train_group_medians=None, train_type_medians=None):
    d = val.normalized(raw, "deux")
    f = pd.DataFrame(index=raw.index)
    f["market_gap"] = economical["market_log_price_gap_oof"].to_numpy(float)
    f["log_price"] = np.log1p(d.price_mad.to_numpy(float))
    f["reg_year"] = pd.to_numeric(d.reg_year, errors="coerce").to_numpy(float)
    km = pd.to_numeric(d.km, errors="coerce").to_numpy(float)
    f["km_missing"] = np.isnan(km).astype(float)
    f["log_km"] = np.log1p(np.maximum(km, 0))
    f["log_engine"] = np.log(np.maximum(pd.to_numeric(d.engine_l, errors="coerce"), .1))
    f["fiscal_power"] = pd.to_numeric(d.fiscal_power, errors="coerce").to_numpy(float)
    f["seller_n_ads_log"] = np.log1p(pd.to_numeric(d.seller_n_ads, errors="coerce").to_numpy(float))
    f["seller_since_log"] = np.log1p(pd.to_numeric(d.seller_since_months, errors="coerce").to_numpy(float))
    for c in ["n_photos", "desc_length"]:
        f["log_" + c] = np.log1p(pd.to_numeric(d[c], errors="coerce").fillna(0).to_numpy(float))
    f["title_length"] = pd.to_numeric(d.title_length, errors="coerce").to_numpy(float)
    f["phone_verified"] = pd.to_numeric(d.phone_verified, errors="coerce").to_numpy(float)
    f["price_firm"] = pd.to_numeric(d.price_firm, errors="coerce").to_numpy(float)
    for c in CAT:
        f[c] = d[c].astype("string").fillna("__MISSING__").to_numpy()
    cohort = (np.floor(f.reg_year / 5) * 5).fillna(-1).astype(int).astype(str)
    f["cohort"] = f.seller_type.astype(str) + "|" + cohort
    if train_group_medians is None:
        # Called on the outer training frame first; these medians are target-free.
        med = f.groupby("cohort")[["log_n_photos", "log_desc_length"]].median()
        typ = f.groupby("seller_type")[["log_n_photos", "log_desc_length"]].median()
    else:
        med, typ = train_group_medians, train_type_medians
    for rawcol, outcol in [("log_n_photos", "photos_relative"),
                           ("log_desc_length", "description_relative")]:
        fallback = f.seller_type.map(typ[rawcol]).fillna(float(typ[rawcol].median()))
        local = f.cohort.map(med[rawcol]).fillna(fallback)
        f[outcol] = f[rawcol] - local
    return f, med, typ


def matrices(train: pd.DataFrame, query: pd.DataFrame, xtr, xq):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                      min_frequency=12,
                                                      sparse_output=False))])
    prep = ColumnTransformer([("num", numeric, NUM), ("cat", categorical, CAT)],
                             sparse_threshold=0)
    x = prep.fit_transform(xtr).astype(float)
    z = prep.transform(xq).astype(float)
    names = prep.get_feature_names_out().tolist()
    X = np.column_stack([np.ones(len(x)), x])
    Q = np.column_stack([np.ones(len(z)), z])
    gate_idx = [i + 1 for i, n in enumerate(names)
                if any(n == "num__" + k for k in GATE_NUM)
                or n.startswith("num__" + "photos_relative")
                or n.startswith("num__" + "description_relative")
                or n.startswith("cat__seller_type_")
                or n.startswith("cat__fuel_")]
    G = np.column_stack([np.ones(len(x)), x[:, np.asarray(gate_idx) - 1]])
    H = np.column_stack([np.ones(len(z)), z[:, np.asarray(gate_idx) - 1]])
    return X, Q, G, H


def _component_logprob(mu, log_scale, lo, hi):
    scale = np.exp(log_scale)
    a = np.clip((hi - mu) / scale, -100, 100)
    b = np.clip((lo - mu) / scale, -100, 100)
    ca, cb = expit(a), expit(b)
    fa, fb = ca * (1 - ca), cb * (1 - cb)
    diff = np.maximum(ca - cb, 1e-300)
    s0 = np.clip(expit((mu - FLOOR) / scale), 1e-14, 1 - 1e-14)
    logq = np.log(diff) - np.log(s0)
    dmu = ((-fa + fb) / (scale * diff)) - (1 - s0) / scale
    dlogs = ((-a * fa + b * fb) / diff) + (1 - s0) * ((mu - FLOOR) / scale)
    return logq, dmu, dlogs


def _softplus(x):
    return np.logaddexp(0., x)


def _inv_softplus(x):
    x = max(float(x), .05)
    return float(np.log(np.expm1(min(x, 30.))))


def fit_density(X, G, y, kind: str):
    pos = y >= 0.4
    xp, yp = X[pos], y[pos]
    lo = np.maximum(FLOOR, yp - EPS_BIN)
    hi = yp + EPS_BIN
    p, q = X.shape[1], G.shape[1]
    qs = np.quantile(yp, [.25, .45, .70, .85])
    lam_beta, lam_gate, lam_scale = .015, .04, .01

    if kind == "single":
        def unpack(v): return v[:p], v[p]
        init = np.zeros(p + 1); init[0] = qs[1]; init[p] = np.log(max(np.std(yp) * .5, .8))
        bounds = [(None, None)] * p + [(np.log(.25), np.log(35.))]
    else:
        # Le second régime a une localisation d'intercept supérieure (ordre fixé).
        # Ses pentes restent distinctes, permettant des trajectoires différentes.
        n_gate = 1 if kind == "constant" else q
        def unpack(v):
            b1 = v[:p]
            delta = _softplus(v[p])
            b2 = np.r_[b1[0] + delta, v[p + 1:p + 1 + p - 1]]
            s1, s2 = v[p + p], v[p + p + 1]
            g = v[p + p + 2:p + p + 2 + n_gate]
            return b1, b2, delta, s1, s2, g
        npar = p + 1 + (p - 1) + 2 + n_gate
        init = np.zeros(npar)
        init[0] = qs[0]
        init[p] = _inv_softplus(qs[2] - qs[0])
        init[p + 1:p + p] = 0.
        init[p + p] = np.log(max(np.std(yp) * .25, .8))
        init[p + p + 1] = np.log(max(np.std(yp) * .55, 1.5))
        if kind == "constant":
            init[-1] = 0.
        bounds = [(None, None)] * npar
        bounds[p] = (-4., 5.)
        bounds[p + p] = bounds[p + p + 1] = (np.log(.25), np.log(35.))
        bounds[p + p + 2:] = [(-8., 8.)] * n_gate

    def objective(v):
        if kind == "single":
            beta, ls = unpack(v)
            mu = xp @ beta
            lp, dm, ds = _component_logprob(mu, ls, lo, hi)
            loss = -float(lp.mean())
            grad = np.r_[xp.T @ (-dm / len(yp)), -ds.mean()]
            pen = .5 * lam_beta * float(beta[1:] @ beta[1:]) + .5 * lam_scale * (ls - np.log(3.)) ** 2
            grad[1:p] += lam_beta * beta[1:]
            grad[p] += lam_scale * (ls - np.log(3.))
            return loss + pen, grad
        b1, b2, delta, ls1, ls2, gate = unpack(v)
        mu1, mu2 = xp @ b1, xp @ b2
        l1, dm1, ds1 = _component_logprob(mu1, ls1, lo, hi)
        l2, dm2, ds2 = _component_logprob(mu2, ls2, lo, hi)
        if kind == "constant":
            logits = np.full(len(yp), gate[0])
        else:
            logits = G[pos] @ gate
        pi = np.clip(expit(np.clip(logits, -30, 30)), 1e-12, 1 - 1e-12)
        a1, a2 = np.log(pi) + l1, np.log1p(-pi) + l2
        lm = np.logaddexp(a1, a2)
        r1, r2 = np.exp(a1 - lm), np.exp(a2 - lm)
        loss = -float(lm.mean())
        gm1 = xp.T @ (-r1 * dm1 / len(yp))
        gm2 = xp.T @ (-r2 * dm2 / len(yp))
        gd0 = gm2[0] * expit(v[p])
        gb1 = gm1.copy(); gb1[0] += gm2[0]
        gb2 = gm2[1:]
        gls1 = -float(np.mean(r1 * ds1))
        gls2 = -float(np.mean(r2 * ds2))
        if kind == "constant":
            gg = np.array([float(np.mean(pi - r1))])
        else:
            gg = G[pos].T @ ((pi - r1) / len(yp))
        pen = (.5 * lam_beta * (float(b1[1:] @ b1[1:]) + float(b2[1:] @ b2[1:]))
               + .5 * lam_scale * ((ls1 - np.log(2.5)) ** 2 + (ls2 - np.log(5.)) ** 2))
        gb1[1:] += lam_beta * b1[1:]
        gb2 += lam_beta * b2[1:]
        gls1 += lam_scale * (ls1 - np.log(2.5))
        gls2 += lam_scale * (ls2 - np.log(5.))
        if kind == "constant":
            gg[0] += lam_gate * gate[0]
            pen += .5 * lam_gate * gate[0] ** 2
        else:
            gg[1:] += lam_gate * gate[1:]
            pen += .5 * lam_gate * float(gate[1:] @ gate[1:])
        grad = np.r_[gb1, gd0, gb2, gls1, gls2, gg]
        return loss + pen, grad

    starts = [init]
    if kind != "single":
        # Deux initialisations déterministes fixées avant l'évaluation externe.
        alt = init.copy()
        alt[0] = qs[0] * .8
        alt[p] = _inv_softplus(qs[3] - alt[0])
        alt[p + p] += np.log(.85)
        alt[p + p + 1] += np.log(1.15)
        starts.append(alt)
    results = [minimize(objective, s, method="L-BFGS-B", jac=True, bounds=bounds,
                        options={"maxiter": MAXITER, "ftol": 1e-9, "gtol": 1e-5,
                                 "maxls": 30}) for s in starts]
    best = min(results, key=lambda r: float(r.fun) if np.isfinite(r.fun) else np.inf)
    return {"kind": kind, "theta": best.x, "success": bool(best.success),
            "message": str(best.message), "nit": int(best.nit),
            "objective": float(best.fun), "n_positive": int(pos.sum()),
            "starts": [{"success": bool(r.success), "nit": int(r.nit),
                        "objective": float(r.fun), "message": str(r.message)} for r in results]}


def unpack_predict(fit, X, G):
    kind, v = fit["kind"], fit["theta"]
    p = X.shape[1]
    if kind == "single":
        b1, ls1 = v[:p], v[p]
        mu1 = X @ b1
        scale = np.full(len(X), np.exp(ls1))
        return mu1, mu1, scale, scale, np.full(len(X), .5)
    q = G.shape[1]
    b1 = v[:p]; delta = _softplus(v[p])
    b2 = np.r_[b1[0] + delta, v[p + 1:p + p]]
    ls1, ls2 = v[p + p], v[p + p + 1]
    gate = v[p + p + 2:]
    mu1, mu2 = X @ b1, X @ b2
    pi = np.full(len(X), expit(gate[0])) if kind == "constant" else expit(np.clip(G @ gate, -30, 30))
    return mu1, mu2, np.full(len(X), np.exp(ls1)), np.full(len(X), np.exp(ls2)), pi


def positive_cdf(x, mu, scale):
    # Logistic tronquée à FLOOR, avec masse intégrée dans les intervalles de 0,1.
    f = expit(np.clip((x - mu) / scale, -100, 100))
    ff = expit(np.clip((FLOOR - mu) / scale, -100, 100))
    den = np.maximum(1 - ff, 1e-14)
    return np.clip((f - ff) / den, 0., 1.)


def predict_median(fit, X, G, pzero, p03):
    mu1, mu2, s1, s2, pi = unpack_predict(fit, X, G)
    # Médiane discrète complète : masses atomiques à 0 et 0,3, puis bins >=0,4.
    out = np.zeros(len(X))
    at03 = (pzero < .5) & (pzero + p03 >= .5)
    out[at03] = .3
    need = pzero + p03 < .5
    if not need.any(): return out
    target = (.5 - pzero[need] - p03[need]) / (1 - pzero[need] - p03[need])
    lo_idx = np.zeros(need.sum(), dtype=int)
    hi_idx = np.full(need.sum(), 996, dtype=int)  # .4 à 100, le dernier bin capte la queue
    inds = np.flatnonzero(need)
    m1, m2, a1, a2, w = mu1[need], mu2[need], s1[need], s2[need], pi[need]
    for _ in range(11):
        mid = (lo_idx + hi_idx) // 2
        upper = .45 + .1 * mid
        c = w * positive_cdf(upper, m1, a1) + (1 - w) * positive_cdf(upper, m2, a2)
        below = c >= target
        hi_idx = np.where(below, mid, hi_idx)
        lo_idx = np.where(below, lo_idx, mid + 1)
    out[inds] = .4 + .1 * lo_idx
    return out


def positive_bin_probability(fit, X, G, y):
    mu1, mu2, s1, s2, pi = unpack_predict(fit, X, G)
    lo = np.maximum(FLOOR, y - EPS_BIN); hi = y + EPS_BIN
    a, _, _ = _component_logprob(mu1, np.log(s1), lo, hi)
    b, _, _ = _component_logprob(mu2, np.log(s2), lo, hi)
    return np.exp(np.logaddexp(np.log(np.clip(pi, 1e-12, 1)) + a,
                               np.log(np.clip(1 - pi, 1e-12, 1)) + b))


def run_fold(fold, itr, iva, truth, p12):
    train, query = val.T.iloc[itr].copy(), val.T.iloc[iva].copy()
    seed = SEED + 100 * fold
    t0 = time.perf_counter()
    econ_tr, econ_q = val.features(train, query, "deux", seed, False, False)
    raw_tr, med, typ = add_features(train, econ_tr)
    raw_q, _, _ = add_features(query, econ_q, med, typ)
    X, Q, G, H = matrices(train, query, raw_tr, raw_q)
    y = truth[itr]
    # Hurdle factorization: P(Y=0|X) and a rounded, interval-censored positive law.
    atom_class = np.where(y == 0, 0, np.where(y == .3, 1, 2))
    p_atom = LogisticRegression(C=.35, max_iter=500, solver="lbfgs", random_state=SEED + fold)
    p_atom.fit(X[:, 1:], atom_class)
    pclass = p_atom.predict_proba(Q[:, 1:])
    class_col = {int(c): i for i, c in enumerate(p_atom.classes_)}
    pzero = np.clip(pclass[:, class_col[0]], 1e-6, 1 - 1e-6)
    p03 = np.clip(pclass[:, class_col[1]], 1e-6, 1 - 1e-6)
    y_by_fold = {}
    fit_by_name = {}
    pzero_by_name = {}
    positive_prob_by_name = {}
    for name in ["single", "constant", "conditional"]:
        fit = fit_density(X, G, y, name)
        pred = predict_median(fit, Q, H, pzero, p03)
        fit_by_name[name] = fit
        y_by_fold[name] = pred
        pzero_by_name[name] = pzero
        positive_prob_by_name[name] = positive_bin_probability(fit, Q, H, np.full(len(query), .4))
    elapsed = time.perf_counter() - t0
    # Segment labels are descriptive only; target-defined strata are never model inputs.
    mask = {
        "all": np.ones(len(query), bool),
        "firm": query.price_firm.to_numpy() == 1,
        "negotiable": query.price_firm.to_numpy() == 0,
        "old_2011_or_earlier": pd.to_numeric(query.reg_year, errors="coerce").to_numpy() <= 2011,
        "km_missing": query.km.isna().to_numpy(),
        "neg_old": (query.price_firm.to_numpy() == 0) & (pd.to_numeric(query.reg_year, errors="coerce").to_numpy() <= 2011),
        "neg_km_missing": (query.price_firm.to_numpy() == 0) & query.km.isna().to_numpy(),
        "discount_ge15_diagnostic": val.Y[iva] >= 15,
        "discount_ge25_diagnostic": val.Y[iva] >= 25,
    }
    rows = []
    for seg, m in mask.items():
        if not m.any(): continue
        rows.append({"fold": fold, "segment": seg, "n": int(m.sum()),
                     "observed_zero_rate": float(np.mean(val.Y[iva][m] == 0)),
                     "observed_03_rate": float(np.mean(val.Y[iva][m] == .3)),
                     "P12_MAE": float(np.mean(np.abs(val.Y[iva][m] - p12[iva][m]))),
                     **{f"{nm}_MAE": float(np.mean(np.abs(val.Y[iva][m] - y_by_fold[nm][m]))) for nm in fit_by_name},
                     **{f"{nm}_pred_zero_rate": float(np.mean(pzero_by_name[nm][m])) for nm in fit_by_name},
                     **{f"{nm}_pred_03_rate": float(np.mean(p03[m])) for nm in fit_by_name}})
    summaries = []
    for nm, fit in fit_by_name.items():
        yp = val.Y[iva]
        probs = positive_prob_by_name[nm]
        loglik = np.empty(len(yp))
        zero_mask, atom03_mask, cont_mask = yp == 0, yp == .3, yp >= .4
        loglik[zero_mask] = np.log(pzero[zero_mask])
        loglik[atom03_mask] = np.log(p03[atom03_mask])
        p_cont = np.maximum(1 - pzero[cont_mask] - p03[cont_mask], 1e-8)
        loglik[cont_mask] = (np.log(p_cont) + np.log(np.maximum(
            positive_bin_probability(fit, Q[cont_mask], H[cont_mask], yp[cont_mask]), 1e-300)))
        summaries.append({"fold": fold, "model": nm, "n_train": len(itr), "n_validation": len(iva),
                          "MAE": float(np.mean(np.abs(yp - y_by_fold[nm]))),
                          "P12_MAE": float(np.mean(np.abs(yp - p12[iva]))),
                          "gain_vs_P12": float(np.mean(np.abs(yp - p12[iva])) - np.mean(np.abs(yp - y_by_fold[nm]))),
                          "observed_zero_rate": float(np.mean(yp == 0)), "predicted_zero_rate": float(np.mean(pzero)),
                          "observed_03_rate": float(np.mean(yp == .3)),
                          "predicted_03_rate": float(np.mean(p03)),
                          "zero_brier": float(np.mean((pzero - (yp == 0)) ** 2)),
                          "full_interval_NLL": float(-np.mean(loglik)),
                          "optimizer_success": fit["success"], "optimizer_message": fit["message"],
                          "optimizer_nit": fit["nit"], "training_objective": fit["objective"],
                          "starts": fit["starts"], "elapsed_seconds_fold_all_models": elapsed})
    pred_out = {"idx": iva, "P12": p12[iva], **y_by_fold}
    return summaries, rows, pred_out


def main():
    tstart = time.perf_counter()
    y = val.Y
    p9 = np.load(ROOT / "research/campagne_p9/lambda12_oof_predictions.npz")
    p10 = np.load(ROOT / "research/campagne_p10/rank2_full_oof_predictions.npz")
    idx9, idx10 = p9["idx"], p10["idx"]
    assert np.array_equal(np.sort(idx9), np.arange(len(y)))
    assert np.array_equal(np.sort(idx10), np.arange(len(y)))
    s5 = p9["lambda1"][np.argsort(idx9)]
    s6 = p10["rank2"][np.argsort(idx10)]
    p12 = .5 * (s5 + s6)
    # Exact same KFold partitions as P12. No reserved partition is loaded.
    all_scores, all_segments, pred_parts = [], [], []
    folds = val.partitions("42") if False else list(__import__("sklearn.model_selection", fromlist=["KFold"]).KFold(5, shuffle=True, random_state=SEED).split(val.T))
    assert len(folds) == 5
    for fold, (itr, iva) in enumerate(folds[:2], 1):
        # Match archived P12 fold IDs before spending any fit time.
        assert np.all(p9["fold"][np.argsort(idx9)][iva] == fold)
        print(f"P14 fold {fold}/2: {len(itr)} train, {len(iva)} validation", flush=True)
        scores, segments, pred = run_fold(fold, itr, iva, y, p12)
        all_scores.extend(scores); all_segments.extend(segments); pred_parts.append(pred)
        pd.DataFrame(scores).to_csv(OUT / f"fold{fold}_scores.csv", index=False)
        pd.DataFrame(segments).to_csv(OUT / f"fold{fold}_segments.csv", index=False)
        np.savez_compressed(OUT / f"fold{fold}_predictions.npz", **pred)
        print(pd.DataFrame(scores)[["model", "MAE", "P12_MAE", "gain_vs_P12", "optimizer_success", "optimizer_nit"]].to_string(index=False), flush=True)
    scores_df = pd.DataFrame(all_scores)
    scores_df.to_csv(OUT / "scores_by_fold.csv", index=False)
    pd.DataFrame(all_segments).to_csv(OUT / "segments_by_fold.csv", index=False)
    combined = {}
    idx = np.concatenate([p["idx"] for p in pred_parts])
    truth = y[idx]
    for name in ["P12", "single", "constant", "conditional"]:
        pred = np.concatenate([p[name] for p in pred_parts])
        combined[name] = {"MAE": float(np.mean(np.abs(truth - pred))), "n": int(len(idx))}
    # Paired seller-cluster bootstrap for each candidate vs frozen P12 on the two folds.
    seller = val.T.iloc[idx].seller_id.astype(str).to_numpy()
    codes, uniques = pd.factorize(seller)
    rng = np.random.default_rng(202614)
    boot = {}
    for name in ["single", "constant", "conditional"]:
        pred = np.concatenate([p[name] for p in pred_parts])
        base_loss = np.abs(truth - np.concatenate([p["P12"] for p in pred_parts]))
        cand_loss = np.abs(truth - pred)
        sg = np.bincount(codes)
        ss = np.column_stack([sg, np.bincount(codes, weights=base_loss), np.bincount(codes, weights=cand_loss)])
        reps = np.empty(3000)
        for i in range(0, len(reps), 100):
            take = rng.integers(0, len(uniques), size=(100, len(uniques)))
            sums = ss[take].sum(axis=1)
            reps[i:i+100] = sums[:, 1] / sums[:, 0] - sums[:, 2] / sums[:, 0]
        boot[name] = {"mean_gain": float(base_loss.mean() - cand_loss.mean()),
                      "seller_cluster_bootstrap_95": [float(x) for x in np.quantile(reps, [.025, .975])],
                      "fraction_resamples_positive": float(np.mean(reps > 0))}
    result = {"status": "initial_two_folds_complete", "seed": SEED, "folds": [1, 2],
              "P12_definition": "0.5 * (P9 lambda=1 OOF + P10 rank2 OOF)",
              "models": combined, "paired_seller_bootstrap": boot,
              "runtime_seconds": time.perf_counter() - tstart,
              "reserved_partitions_loaded": [], "external_data_used": False,
              "n_messages_used": False, "submission_created": False}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
