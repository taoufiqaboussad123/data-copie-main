"""P4 screen: sparse, partially pooled version-text terms in decote_net Ridge."""
from pathlib import Path
import re
import time
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from research.campagne_01 import validation as val, decote as dec, temoin
from research.campagne_01.distribution import inner_splits

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = 314159
TOK_RE = re.compile(r"[a-z0-9]+")
STOP = {"1d", "2d", "3d", "4d", "5d", "6d", "auto", "hatchback", "saloon",
        "estate", "coupe", "cabriolet", "convertible", "suv", "mpv"}
HP_RE = re.compile(r"\b(\d{2,3})\s*(?:bhp|hp|ps)\b", re.I)


def tokens(s):
    if pd.isna(s):
        return []
    return [x for x in TOK_RE.findall(str(s).lower()) if x not in STOP and not x.isdigit()]


def pooled_text_design(fit, apply):
    """Build tokens from fit-only vocabulary; apply-only terms are unseen."""
    ftok = [tokens(s) for s in fit.version]
    atok = [tokens(s) for s in apply.version]
    counts = Counter(t for row in ftok for t in set(row))
    pair_counts = Counter((m, t) for m, row in zip(fit.make.astype(str), ftok) for t in set(row))
    vocab = {t for t, n in counts.items() if n >= 12}
    pairs = {k for k, n in pair_counts.items() if n >= 10 and k[1] in vocab}

    def convert(df, rows):
        out = []
        for (_, rec), rowtok in zip(df.iterrows(), rows):
            d = {}
            for t in set(rowtok) & vocab:
                d["ver_tok=" + t] = .45
                key = (str(rec.make), t)
                if key in pairs:
                    d["make_ver_tok=" + key[0] + "|" + key[1]] = .25
            version = "" if pd.isna(rec.version) else str(rec.version)
            d["ver_missing"] = float(pd.isna(rec.version))
            d["ver_log_chars"] = np.log1p(len(version))
            hp = HP_RE.search(version)
            if hp:
                d["ver_hp"] = float(hp.group(1)) / 100
                d["ver_hp_missing"] = 0.0
            else:
                d["ver_hp"] = 0.0
                d["ver_hp_missing"] = 1.0
            out.append(d)
        return out
    return convert(fit, ftok), convert(apply, atok)


def ridge_version(tr, va, seed, grp, n, *, affiche):
    z, w = dec.normalized(tr, "deux"), dec.normalized(va, "deux")
    px = z.price_mad.to_numpy()
    y = np.log(px if affiche else px * (1 - z.discount.to_numpy() / 100))
    oof, external = np.full(len(tr), np.nan), []
    for j, (ia, ib) in enumerate(inner_splits(tr, seed, grp, n)):
        fit, held = tr.iloc[ia], tr.iloc[ib]
        xtok, htok = pooled_text_design(fit, pd.concat([held, va]))
        basefit = dec.design(fit)
        basehold = dec.design(held) + dec.design(va)
        x = [a | b for a, b in zip(basefit, xtok)]
        h = [a | b for a, b in zip(basehold, htok)]
        enc = DictVectorizer()
        a = enc.fit_transform(x)
        hold = enc.transform(h)
        model = Ridge(alpha=1.5, solver="lsqr", tol=1e-6).fit(a, y[ia])
        pred = model.predict(hold)
        oof[ib] = pred[:len(ib)]
        external.append(pred[len(ib):])
    assert np.isfinite(oof).all()
    est = np.mean(external, axis=0)
    return np.log(px) - oof, np.log(w.price_mad.to_numpy()) - est, np.exp(est)


def run_screen():
    name = "p4_screen"
    val.protocols[name] = (SEED, False)
    rows = []
    for fold, (itr, iva) in enumerate(val.partitions(name)[:2], 1):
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
            candidate = temoin.compare(name, fold, itr, iva, ridge_version, dec.arms)
            tcand = time.perf_counter() - start
            for arm in ("decote_net",):
                mae0 = float(np.mean(np.abs(original.to_numpy() - base[arm])))
                mae1 = float(np.mean(np.abs(original.to_numpy() - candidate[arm])))
                row = dict(seed=SEED, fold=fold, arm=arm, mae_decote_net=mae0,
                    mae_version_hierarchy=mae1, gain=mae0 - mae1,
                    seconds_baseline=tbase, seconds_candidate=tcand, n=len(iva),
                    version_missing=int(val.T.iloc[iva].version.isna().sum()))
                rows.append(row)
                print(row, flush=True)
        finally:
            val.T.loc[iva, "discount"] = original
            val.Y = temoin.Y = dec.Y = yback
    path = OUT / "screen_version_hierarchy.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print("saved", path, "mean_gain", np.mean([r["gain"] for r in rows]), flush=True)


if __name__ == "__main__":
    run_screen()
