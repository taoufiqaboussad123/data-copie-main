"""Comparaison des corrections archivées, sans ajustement de modèle."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import hashlib
import itertools
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SHA = "a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    start = time.perf_counter()
    path = ROOT / "data/train.csv"
    assert sha(path) == SHA
    d = pd.read_csv(path, usecols=["id", "discount", "seller_id", "seller_type",
                                   "city", "price_firm", "reg_year", "km"])
    assert len(d) == 5000 and d.id.is_unique
    paths = {n: ROOT / f"research/campagne_p{n}/oof_aligned.npz" for n in (45, 48, 54, 55)}
    archives = {}
    for n, p in paths.items():
        with np.load(p, allow_pickle=False) as z:
            archives[n] = {k: z[k].copy() for k in z.files}
        assert np.array_equal(archives[n]["id"], d.id.to_numpy(dtype=str))
    a, r, q, t = (archives[n] for n in (45, 48, 54, 55))
    fold = r["fold"]
    for z in (a, q, t):
        assert np.array_equal(z["fold"], fold)
    for j, (it, iv) in enumerate(KFold(5, shuffle=True, random_state=220319).split(d), 1):
        assert np.array_equal(iv, np.flatnonzero(fold == j))
        assert not np.intersect1d(it, iv).size
    s11 = r["s11"]
    for other in (q["s11"], t["s11"], a["adaptive"]):
        assert np.allclose(s11, other, atol=1e-12, rtol=0)
    target = (d.price_firm.eq(0) & d.reg_year.le(2011) & d.km.isna()).to_numpy()
    assert np.array_equal(target, t["target"])
    assert np.allclose(t["p54_segment"], np.where(target, q["p54"], s11), atol=1e-12, rtol=0)
    p55, p48 = t["p54_segment"], r["radial"]
    pred = np.column_stack([s11, p55, p48, np.clip(s11 + (p55-s11) + (p48-s11), 0, 100)])
    assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 100)).all()
    y = d.discount.to_numpy(float)
    loss = abs(y[:, None] - pred)
    names = ["S11", "P55_cible", "P48_radial", "combinaison"]
    pairs = list(itertools.combinations(range(4), 2))
    gain = np.column_stack([loss[:, i] - loss[:, j] for i, j in pairs])
    codes, labels = pd.factorize(d.seller_id.astype(str))
    ng = len(labels)
    rng = np.random.default_rng(720072)
    masks = {
        "all": np.ones(len(d), bool), "old_flex_missing": target,
        "other_flexible": d.price_firm.eq(0).to_numpy() & ~target,
        "firm": d.price_firm.eq(1).to_numpy(),
        "dealer": d.seller_type.eq("dealer").to_numpy(),
        "private": d.seller_type.eq("private").to_numpy(),
        "km_missing": d.km.isna().to_numpy(), "km_known": d.km.notna().to_numpy(),
    }
    results = {}
    for name, mask in masks.items():
        count = np.bincount(codes[mask], minlength=ng)
        sums = np.column_stack([np.bincount(codes[mask], weights=gain[mask, j], minlength=ng)
                                for j in range(len(pairs))])
        draws = []
        for _ in range(200):
            ix = rng.integers(0, ng, size=(50, ng))
            den = count[ix].sum(axis=1)
            draws.append(sums[ix].sum(axis=1)[den > 0] / den[den > 0, None])
        draws = np.concatenate(draws)
        alpha = .05 / (2 * len(pairs)) if name == "all" else .025
        ci = np.quantile(draws, [alpha, 1-alpha], axis=0)
        comparisons = {}
        for k, (i, j) in enumerate(pairs):
            comparisons[names[i] + "_vers_" + names[j]] = dict(
                gain=float(gain[mask, k].mean()), ci=ci[:, k].tolist(),
                fold_gain=[float(gain[mask & (fold == f), k].mean())
                           if np.any(mask & (fold == f)) else None for f in range(1, 6)])
        results[name] = dict(n=int(mask.sum()), mae=dict(zip(names, loss[mask].mean(0).tolist())),
            mae_contribution=dict(zip(names, (loss[mask].sum(0) / len(d)).tolist())),
            comparisons=comparisons)
    delta55, delta48 = p55-s11, p48-s11
    both = (abs(delta55)>1e-12) & (abs(delta48)>1e-12)
    synergy = (loss[:, 0]-loss[:, 3]) - (loss[:, 0]-loss[:, 1]) - (loss[:, 0]-loss[:, 2])
    complementarity = dict(
        changed_p55=int((abs(delta55)>1e-12).sum()), changed_p48=int((abs(delta48)>1e-12).sum()),
        overlap=int(both.sum()), opposite_signs=int((both & (delta55*delta48 < 0)).sum()),
        delta_correlation=float(np.corrcoef(delta55, delta48)[0, 1]),
        overlap_correlation=float(np.corrcoef(delta55[both], delta48[both])[0, 1]) if both.sum()>1 else None,
        interaction_gain=float(synergy.mean()),
        residual_correlation=float(np.corrcoef(y-p55, y-p48)[0, 1]))
    result = dict(seed=220319, bootstrap_seed=720072, bootstrap_draws=10000,
        global_ci="Bonferroni 95% sur 6 comparaisons", segment_ci="95% descriptif",
        seconds=time.perf_counter()-start, segments=results, complementarity=complementarity,
        sha256={"data/train.csv": SHA, **{str(p.relative_to(ROOT)): sha(p) for p in paths.values()}})
    (OUT / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    np.savez_compressed(OUT / "oof_combined.npz", id=d.id.to_numpy(dtype=str), fold=fold,
                        **dict(zip(names, pred.T)))
    print(json.dumps(dict(mae=results["all"]["mae"], complementarity=complementarity,
                          seconds=result["seconds"]), indent=2))

if __name__ == "__main__":
    main()
