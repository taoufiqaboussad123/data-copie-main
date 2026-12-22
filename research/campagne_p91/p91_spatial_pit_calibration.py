"""P91 - Spatial PIT calibration, exploratory only; no submission.

Run from the repository containing the official train and P83 archives:
    python p91_spatial_pit_calibration.py --root . --output research/campagne_p91
Optional exact replacement of the original local PIT quantile; this needs
the original reproducible P22/P28 environment and sources:
    python p91_spatial_pit_calibration.py --root . --output research/campagne_p91_exact --exact
This script will not overwrite existing output directories.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.model_selection import GroupKFold

SEEDS = (84471613, 84471614)
SHA = "a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"


def geo_pit(d, train, query, pit):
    """Estimate a smooth PIT location in each city, using outer train only."""
    firm = d.price_firm.to_numpy() == 1
    city = d.city.to_numpy()
    xy = d[["lat", "lon"]].to_numpy()
    out = np.full(len(query), np.median(pit[~firm[train]]))
    kernels = {}
    for c in np.unique(city[query]):
        i = np.flatnonzero((city[train] == c) & ~firm[train])
        j = np.flatnonzero(city[query] == c)
        if len(i) < 10:
            continue
        X, V = xy[train[i]], xy[query[j]]
        center = X.mean(0)
        # Coordinates in hundredths of a degree, not physical kilometers.
        X, V = (X - center)*100, (V - center)*100
        z = ndtri(np.clip(pit[i], .005, .995))
        kernel = (ConstantKernel(.1, (.001, 2)) *
                  Matern(length_scale=1., length_scale_bounds=(.2, 10), nu=1.5)
                  + WhiteKernel(.9, (.15, 3)))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False,
                                     random_state=9102, n_restarts_optimizer=0)
        gp.fit(X, z)
        out[j] = ndtr(gp.predict(V))
        kernels[str(c)] = str(gp.kernel_)
    return out, kernels


def feature_frames(d, p, t3, s11, local, gp):
    x = pd.DataFrame(dict(
        p=p, t3=t3, s11=s11, firm=d.price_firm,
        dealer=d.seller_type.eq("dealer").astype(int),
        km_na=d.km.isna().astype(int), age=2019-d.reg_year,
        logprice=np.log(np.where(d.price_mad < 1000, d.price_mad*1000, d.price_mad)),
        photo=d.n_photos, logdesc=np.log1p(d.desc_length),
        service_yes=d.service_history.eq("oui").astype(int),
        service_no=d.service_history.eq("non").astype(int),
        km=np.log1p(d.km),
    ))
    return x, x.assign(local=local, gp=gp, gp_delta=gp-local)


def median_residual_fit(X, y, p, train, query):
    model = HistGradientBoostingRegressor(
        loss="quantile", quantile=.5, max_iter=90, max_leaf_nodes=7,
        min_samples_leaf=30, learning_rate=.045, l2_regularization=8,
        random_state=9111)
    model.fit(X[train], y[train]-p[train])
    return np.clip(p[query]+model.predict(X[query]), 0, 100)


def same_fold_calibration(d, fold, p, t3, s11, local, gp):
    y = d.discount.to_numpy(float)
    groups = d.seller_id.astype(str).to_numpy()
    raw, spatial = feature_frames(d, p, t3, s11, local, gp)
    raw, spatial = raw.to_numpy(float), spatial.to_numpy(float)
    bins = np.digitize(p, [0, .3, 2, 5, 10], right=True)
    ans = {k: p.copy() for k in ("T4", "atom_only", "raw_HGB", "geo_HGB",
                                  "atom_geo_HGB", "conditional_atom_gp")}
    mass = np.where(t3 == 0, 0, np.where(t3 == .3, 1, 2))
    flex = d.price_firm.eq(0).to_numpy()
    coverage = np.zeros(len(d), int)
    for f in range(1, 6):
        idx = np.flatnonzero(fold == f)
        for a, b in GroupKFold(5).split(idx, groups=groups[idx]):
            it, iv = idx[a], idx[b]
            assert not set(groups[it]) & set(groups[iv])
            coverage[iv] += 1
            ans["raw_HGB"][iv] = median_residual_fit(raw, y, p, it, iv)
            ans["geo_HGB"][iv] = median_residual_fit(spatial, y, p, it, iv)
            for k in range(6):
                tr, va = it[bins[it] == k], iv[bins[iv] == k]
                if len(tr) < 10:
                    continue
                if k in (1, 2):
                    ans["atom_only"][va] = np.median(y[tr])
                else:
                    bias = np.median(y[tr]-p[tr])*len(tr)/(len(tr)+20)
                    ans["atom_only"][va] = np.clip(p[va]+bias, 0, 100)
            low = (p[iv] > 0) & (p[iv] <= 2)
            ans["atom_geo_HGB"][iv] = ans["geo_HGB"][iv]
            ans["atom_geo_HGB"][iv[low]] = ans["atom_only"][iv[low]]
            # Post-diagnostic sensitivity; not a preregistered hypothesis.
            ans["conditional_atom_gp"][iv] = ans["geo_HGB"][iv]
            for bb in (1, 2, 3):
                for ss in (0, 1, 2):
                    qi = iv[(bins[iv] == bb) & (mass[iv] == ss) & flex[iv]]
                    ti = it[(bins[it] == bb) & (mass[it] == ss) & flex[it]]
                    if bb == 3 and ss == 2:
                        continue
                    if len(ti) < 8:
                        ti = it[(bins[it] > 0) & (bins[it] <= 3)
                                & (mass[it] == ss) & flex[it]]
                    if len(ti) >= 12:
                        ans["conditional_atom_gp"][qi] = np.median(y[ti])
                    elif bb in (1, 2):
                        ans["conditional_atom_gp"][qi] = ans["atom_only"][qi]
            qi = iv[(~flex[iv]) & (p[iv] > 1)]
            ans["conditional_atom_gp"][qi] = np.clip(4*p[qi], 0, 100)
    assert (coverage == 1).all()
    return ans


def interval(gain, group):
    """Conditional paired seller bootstrap; not independent confirmation."""
    codes, _ = pd.factorize(group)
    n = codes.max()+1
    v = np.bincount(codes, weights=gain)
    counts = np.bincount(codes)
    rng = np.random.default_rng(910092)
    samples = []
    for _ in range(100):
        kk = rng.integers(n, size=(50, n))
        samples.extend(v[kk].sum(1)/counts[kk].sum(1))
    return np.quantile(samples, [.025, .975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    source = root/"research/campagne_p83_quater_reprise"
    path = root/"data/train.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    d = pd.read_csv(path, usecols=lambda c: c != "n_messages")
    assert len(d) == 5000 and d.id.is_unique
    y = d.discount.to_numpy(float)
    groups = d.seller_id.astype(str).to_numpy()
    n = len(d)
    if args.exact:
        # Requires original lightgbm/catboost and compatible historical
        # versions. This branch has NOT been executed in the analysis runtime.
        sys.path.insert(0, str(root))
        from research.campagne_p83_bis import pilote as b
    out.mkdir(parents=True)
    metrics, all_gains = [], {}
    for seed in SEEDS:
        p, t3, s11, local, gp, exact = [np.full(n, np.nan) for _ in range(6)]
        folds = np.zeros(n, int)
        for f in range(1, 6):
            fn = source/f"fold_{seed}_{f}.npz"
            with np.load(fn, allow_pickle=False) as z:
                it, iv = z["train_idx"], z["idx"]
                assert not np.intersect1d(it, iv).size
                assert len(it) == 4000 and len(iv) == 1000
                assert np.array_equal(d.id.iloc[iv].to_numpy(str), z["id"])
                assert np.allclose(z["T4"], .5*z["S11"]+.5*z["T3"], rtol=0, atol=1e-10)
                assert (folds[iv] == 0).all()
                p[iv], t3[iv], s11[iv] = z["T4"], z["T3"], z["S11"]
                local[iv] = z["local_level"]
                folds[iv] = f
                if args.exact:
                    tr = d.iloc[it].copy().reset_index(drop=True)
                    q = d.iloc[iv].copy().reset_index(drop=True)
                    q["discount"] = np.nan
                    ext = b.p28.raw(tr, q, f)
                    flex = q.price_firm.eq(0).to_numpy()
                    check = z["S11"].copy()
                    check[flex] = b.quantile(ext, local[iv])[flex]
                    parity = float(np.max(np.abs(check-z["T3"])))
                    print(seed, "fold", f, "T3 parity max", repr(parity), flush=True)
                    np.savez_compressed(out/f"cdf_{seed}_{f}.npz", idx=iv, train_idx=it,
                                        parity_max=parity, T3_reconstructed=check, **ext)
                    assert parity < 1e-8, "P83 CDF parity failed"
                gp[iv], kernels = geo_pit(d, it, iv, z["pit_train"])
                if args.exact:
                    new = z["S11"].copy()
                    new[flex] = b.quantile(ext, gp[iv])[flex]
                    exact[iv] = .5*z["S11"]+.5*new
                    np.savez_compressed(out/f"gp_{seed}_{f}.npz", idx=iv, T3_GP=new,
                                        T4_GP=exact[iv], gp_level=gp[iv], local_level=local[iv])
                print(seed, "fold", f, "spatial field fitted", flush=True)
        assert np.all(folds > 0) and np.isfinite([p,t3,s11,local,gp]).all()
        arr = same_fold_calibration(d, folds, p, t3, s11, local, gp)
        if args.exact:
            assert np.isfinite(exact).all()
            arr["exact_GP_T4"] = exact
        base = abs(y-p)
        pred = pd.DataFrame(dict(id=d.id, fold=folds, target=y,
                                 gp_level=gp, local_level=local, **arr))
        pred.to_csv(out/f"oof_{seed}.csv", index=False)
        for name, pred in arr.items():
            gain = base-abs(y-pred)
            all_gains.setdefault(name, []).append(gain)
            lo, hi = interval(gain, groups)
            for f in ["all", 1, 2, 3, 4, 5]:
                mask = np.ones(n, bool) if f == "all" else folds == f
                metrics.append(dict(seed=seed, candidate=name, fold=f,
                                    mae=float(abs(y[mask]-pred[mask]).mean()),
                                    gain=float(gain[mask].mean()),
                                    ci95_low=lo if f == "all" else np.nan,
                                    ci95_high=hi if f == "all" else np.nan,
                                    status="exploratory"))
        pd.DataFrame(metrics).to_csv(out/"results.csv", index=False)
    summary = []
    for name, vals in all_gains.items():
        gain = np.mean(vals, axis=0)
        lo, hi = interval(gain, groups)
        summary.append(dict(candidate=name, gain_mean=float(gain.mean()),
                            ci95_low=lo, ci95_high=hi))
    pd.DataFrame(summary).to_csv(out/"pooled_same_rows.csv", index=False)
    print(pd.DataFrame(metrics).query('fold == "all"').to_string(index=False))
    print("Exploratory. No test predictions, leaderboard tuning, or submission.")


if __name__ == "__main__":
    main()
