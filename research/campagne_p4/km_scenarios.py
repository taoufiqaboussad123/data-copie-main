"""P4 screen: propagate latent mileage scenarios inside every Ridge split.

Uses only official train.csv. No target/feature from held-out rows is exposed to
the price-net Ridge or to the mileage quantile models. This module is additive;
the P3 model and its archive are untouched.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from research.campagne_01 import validation as val, decote as dec, temoin
from research.campagne_01.distribution import inner_splits
from kit.research_four_hypotheses import lgb_frame

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SCREEN_SEED = 314159
CONFIRMATION_SEEDS_RESERVED = (8173, 9029)  # Do not inspect/select on these during screening.
QUANTILES = (0.20, 0.50, 0.80)


def mileage_predictors(df):
    """Official listing/vehicle fields; exclude km itself, target, messages and price."""
    drop = {"id", "discount", "n_messages", "km", "price_mad", "seller_id"}
    x = df[[c for c in df.columns if c not in drop]].copy()
    x["vehicle_age"] = (2026 - df.reg_year).clip(lower=0)
    x["log_seller_ads"] = np.log1p(df.seller_n_ads.clip(lower=0))
    x["log_seller_tenure"] = np.log1p(df.seller_since_months.clip(lower=0))
    return x


def latent_quantiles(fit, apply, seed):
    """Fit 3 conditional mileage quantiles using only known-km rows in fit."""
    known = fit.km.notna().to_numpy()
    if known.sum() < 100:
        med = float(fit.km.median())
        return np.full((len(apply), 3), med)
    xf, xa = mileage_predictors(fit.iloc[np.flatnonzero(known)]), mileage_predictors(apply)
    a, b, cats = lgb_frame(xf, xa)
    y = np.log1p(fit.km.to_numpy(float)[known].clip(0))
    pred = []
    for j, q in enumerate(QUANTILES):
        m = LGBMRegressor(objective="quantile", alpha=q, n_estimators=160,
            num_leaves=12, learning_rate=0.04, min_child_samples=25,
            reg_lambda=5, n_jobs=2, verbosity=-1, random_state=seed + j)
        m.fit(a, y, categorical_feature=cats)
        pred.append(np.expm1(m.predict(b)).clip(0, 1_000_000))
    z = np.column_stack(pred)
    z.sort(axis=1)
    return z


def design_with_scenarios(raw, qkm):
    """Baseline hierarchy plus expected nonlinear mileage bases and dispersion."""
    t = dec.normalized(raw, "deux")
    rows = []
    for pos, x in enumerate(t.itertuples()):
        row = {}
        for col in ["make", "reg_year", "fuel", "body_type", "gearbox", "doors",
                    "seats", "origin", "service_history", "first_owner"]:
            row[col + "=" + str(getattr(x, col))] = 1.0
        model = x.make + "|" + x.model
        row["model=" + model] = 1.0
        row["model_fuel=" + model + "|" + str(x.fuel)] = .55
        row["model_body=" + model + "|" + str(x.body_type)] = .55
        row["year_make=" + str(x.reg_year) + "|" + x.make] = .45
        year = (x.reg_year - 2010) / 5
        row["year"] = year
        row["year2"] = year * year
        row["slope_make=" + x.make] = year * .7
        row["slope_model=" + model] = year * .45
        row["motor"] = np.log(x.engine_l)
        row["fiscal"] = x.fiscal_power / 10
        row["motor_year"] = row["motor"] * year
        row["motor_make=" + x.make] = row["motor"] * .7
        row["motor_model=" + model] = row["motor"] * .6
        if pd.isna(x.km):
            km = np.asarray(qkm[pos], float)
            lk = np.log1p(km / 10000)
            # Average the nonlinear basis over plausible scenarios instead of
            # pretending the median mileage is known exactly.
            row["missing"] = 1.0
            row["miss_year"] = year
            row["km"] = float(np.mean(km / 100000))
            row["km2"] = float(np.mean((km / 100000) ** 2))
            row["logkm"] = float(np.mean(lk))
            row["km_year"] = row["km"] * year
            row["km_spread_log"] = float(np.std(lk))
            row["km_q80_q20_log"] = float(lk[-1] - lk[0])
            row["km_spread_year"] = row["km_spread_log"] * year
            row["km0"] = 0.0
        else:
            km = float(x.km)
            row["km"] = km / 100000
            row["km_year"] = row["km"] * year
            row["km2"] = row["km"] * row["km"]
            row["logkm"] = np.log1p(row["km"] * 10)
            row["km0"] = float(km == 0)
            row["km_spread_log"] = 0.0
            row["km_q80_q20_log"] = 0.0
            row["km_spread_year"] = 0.0
        rows.append(row)
    return rows


def ridge_latent(tr, va, seed, grp, n, *, affiche):
    z, w = dec.normalized(tr, "deux"), dec.normalized(va, "deux")
    px = z.price_mad.to_numpy()
    target_price = px if affiche else px * (1 - z.discount.to_numpy() / 100)
    oof = np.full(len(tr), np.nan)
    ext = []
    for j, (ia, ib) in enumerate(inner_splits(tr, seed, grp, n)):
        fit, held = tr.iloc[ia], tr.iloc[ib]
        combined = pd.concat([fit, held, va], axis=0)
        qall = latent_quantiles(fit, combined, seed + 100 * j + 1)
        qfit = qall[:len(fit)]
        qheld = qall[len(fit):len(fit) + len(held)]
        qva = qall[len(fit) + len(held):]
        x = design_with_scenarios(fit, qfit)
        h = design_with_scenarios(held, qheld)
        b = design_with_scenarios(va, qva)
        enc = DictVectorizer()
        a = enc.fit_transform(x)
        hold = enc.transform(h + b)
        model = Ridge(alpha=1.5, solver="lsqr", tol=1e-6).fit(a, np.log(target_price[ia]))
        pred = model.predict(hold)
        oof[ib] = pred[:len(ib)]
        ext.append(pred[len(ib):])
    assert np.isfinite(oof).all()
    est = np.mean(ext, axis=0)
    return np.log(px) - oof, np.log(w.price_mad.to_numpy()) - est, np.exp(est)


def run_screen():
    name = "p4_screen"
    val.protocols[name] = (SCREEN_SEED, False)
    folds = val.partitions(name)
    assert len(folds) == 5
    rows = []
    for fold, (itr, iva) in enumerate(folds[:2], 1):
        original = val.T.loc[iva, "discount"].copy()
        yback = val.Y
        val.Y = temoin.Y = dec.Y = yback.copy()
        val.T.loc[iva, "discount"] = np.nan
        val.Y[iva] = np.nan
        try:
            start = time.perf_counter()
            base = temoin.compare(name, fold, itr, iva, dec.ridge, dec.arms)
            tbase = time.perf_counter() - start
            start = time.perf_counter()
            candidate = temoin.compare(name, fold, itr, iva, ridge_latent, dec.arms)
            tcand = time.perf_counter() - start
            for arm in ("decote_net",):
                mae_base = float(np.mean(np.abs(original.to_numpy() - base[arm])))
                mae_cand = float(np.mean(np.abs(original.to_numpy() - candidate[arm])))
                rows.append(dict(seed=SCREEN_SEED, fold=fold, arm=arm,
                    mae_decote_net=mae_base, mae_km_scenarios=mae_cand,
                    gain=mae_base-mae_cand, seconds_baseline=tbase,
                    seconds_candidate=tcand, n=len(iva),
                    missing_km=int(val.T.iloc[iva].km.isna().sum())))
                print(rows[-1], flush=True)
        finally:
            val.T.loc[iva, "discount"] = original
            val.Y = temoin.Y = dec.Y = yback
    out = OUT / "screen_km_scenarios.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out, "mean_mae_baseline", np.average([r["mae_decote_net"] for r in rows]),
          "mean_mae_candidate", np.average([r["mae_km_scenarios"] for r in rows]),
          "mean_gain", np.average([r["gain"] for r in rows]), flush=True)


if __name__ == "__main__":
    run_screen()
