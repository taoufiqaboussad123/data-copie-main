"""P7 descriptive market support audit; no fitting to discount or test labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
CAM = ROOT / "research/campagne_01"
OUT = Path(__file__).resolve().parent
TRAIN = pd.read_csv(ROOT / "data/train.csv")


def price(x):
    p = pd.to_numeric(x.price_mad, errors="coerce").to_numpy(float)
    return np.where(p < 1000, p * 1000, p)


def support(train, query, exclude_self=False):
    """Counts of comparable ads and mixed-feature nearest-neighbor distances."""
    tr = train.reset_index(drop=True)
    q = query.reset_index(drop=True)
    tp, qp = price(tr), price(q)
    ty, qy = tr.reg_year.to_numpy(float), q.reg_year.to_numpy(float)
    tkm, qkm = tr.km.to_numpy(float), q.km.to_numpy(float)
    tmiss, qmiss = ~np.isfinite(tkm), ~np.isfinite(qkm)
    tlk = np.log1p(np.where(tmiss, 0, np.maximum(tkm, 0)) / 10000)
    qlk = np.log1p(np.where(qmiss, 0, np.maximum(qkm, 0)) / 10000)
    tmake, qmake = tr.make.astype(str).to_numpy(), q.make.astype(str).to_numpy()
    tmodel, qmodel = tr.model.astype(str).to_numpy(), q.model.astype(str).to_numpy()
    tcity, qcity = tr.city.astype(str).to_numpy(), q.city.astype(str).to_numpy()
    validp = np.isfinite(tp) & (tp > 0)
    tlogp = np.log(np.where(validp, tp, np.nan))
    out = []
    # Each query is compared only to the corresponding outer-fold training rows.
    for i in range(len(q)):
        dm = tmake == qmake[i]
        dmodel = dm & (tmodel == qmodel[i])
        dy = np.abs(ty - qy[i])
        relp = np.abs(tlogp - np.log(qp[i])) if np.isfinite(qp[i]) and qp[i] > 0 else np.full(len(tr), np.inf)
        kmok = np.where(qmiss[i], tmiss, (~tmiss) & (np.abs(tlk - qlk[i]) <= np.log(2)))
        age2 = dy <= 2
        price25 = relp <= np.log(1.25)
        counts = [int(dm.sum()), int(dmodel.sum()), int((dmodel & age2).sum()),
                  int((dmodel & age2 & price25).sum()),
                  int((dmodel & age2 & price25 & kmok).sum()),
                  int((dm & age2 & price25).sum())]
        # Predetermined, scale-aware mixed distance; not fitted using target labels.
        dist = np.sqrt((dy / 3.0) ** 2 + (relp / 0.35) ** 2 +
                       ((tlk - qlk[i]) / 0.70) ** 2 * (~tmiss) * (~qmiss[i]) +
                       (1.5 * (tmiss != qmiss[i])) ** 2 +
                       (2.0 * (tmake != qmake[i])) ** 2 +
                       (2.0 * (tmodel != qmodel[i])) ** 2 +
                       (0.4 * (tcity != qcity[i])) ** 2)
        if exclude_self:
            # Positional leave-one-out for support attached to training rows.
            if len(tr) != len(q):
                raise ValueError("exclude_self requires aligned training/query rows")
            dm[i] = False
            dmodel[i] = False
            dist[i] = np.inf
            # Counts below must also exclude this exact row.
            counts = [int(dm.sum()), int(dmodel.sum()),
                      int((dmodel & age2).sum()),
                      int((dmodel & age2 & price25).sum()),
                      int((dmodel & age2 & price25 & kmok).sum()),
                      int((dm & age2 & price25).sum())]
        nearest = np.partition(dist, min(4, len(dist)-1))[:5]
        out.append(counts + [float(np.min(nearest)), float(np.median(nearest)),
                             int((dist <= 3).sum())])
    return pd.DataFrame(out, columns=["n_make", "n_make_model", "n_model_age2",
        "n_model_age2_price25", "n_model_age2_price25_km2x", "n_make_age2_price25",
        "nn1_distance", "nn5_median_distance", "n_distance_le3"])


def partial_rank_corr(x, y, controls):
    """Partial Spearman correlation, descriptive only."""
    xx = np.asarray(x, float); yy = np.asarray(y, float)
    cc = np.asarray(controls, float)
    ok = np.isfinite(xx) & np.isfinite(yy) & np.isfinite(cc).all(axis=1)
    if ok.sum() < 20:
        return np.nan
    a = np.column_stack([np.ones(ok.sum()), cc[ok]])
    rx, ry = rankdata(xx[ok]), rankdata(yy[ok])
    ex = rx - a @ np.linalg.lstsq(a, rx, rcond=None)[0]
    ey = ry - a @ np.linalg.lstsq(a, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def main():
    observations = []
    for protocol in ("42", "2025"):
        for fold in range(1, 6):
            path = CAM / f"decote_{protocol}_{fold}.npz"
            with np.load(path) as z:
                idx = z["idx"].astype(int)
                pred = z["decote_net"].astype(float)
                net = z["decote_net_prix"].astype(float)
            held = set(idx.tolist())
            fit_idx = np.array([j for j in range(len(TRAIN)) if j not in held], dtype=int)
            q = TRAIN.iloc[idx].reset_index(drop=True)
            s = support(TRAIN.iloc[fit_idx], q)
            px = price(q)
            gap = np.log(np.maximum(px, 1)) - np.log(np.maximum(net, 1))
            for j, rid in enumerate(idx):
                observations.append({"protocol": protocol, "fold": fold, "idx": int(rid),
                    "target": float(TRAIN.discount.iloc[rid]), "prediction": float(pred[j]),
                    "abs_error": float(abs(TRAIN.discount.iloc[rid] - pred[j])),
                    "signed_error": float(TRAIN.discount.iloc[rid] - pred[j]),
                    "predicted_net_log_gap": float(gap[j]), "price_firm": int(q.price_firm.iloc[j]),
                    "age": float(2026-q.reg_year.iloc[j]), "km_missing": int(pd.isna(q.km.iloc[j])),
                    **s.iloc[j].to_dict()})
    d = pd.DataFrame(observations)
    d.to_csv(OUT/"market_support_oof.csv", index=False, float_format="%.7f")
    metrics=[]
    for protocol, g in d.groupby("protocol"):
        ctrl=np.column_stack([g.prediction, g.predicted_net_log_gap, np.log1p(g.age),
                              g.km_missing, g.price_firm])
        for feature in ["n_make_model", "n_model_age2", "n_model_age2_price25",
                        "n_model_age2_price25_km2x", "n_make_age2_price25",
                        "nn1_distance", "nn5_median_distance", "n_distance_le3"]:
            metrics.append({"protocol":protocol,"support_metric":feature,"n":len(g),
                "spearman_abs_error":float(g[feature].corr(g.abs_error,method="spearman")),
                "partial_spearman_abs_error":partial_rank_corr(g[feature],g.abs_error,ctrl),
                "spearman_abs_error_after_market_controls":partial_rank_corr(g[feature],g.abs_error,ctrl)})
    m=pd.DataFrame(metrics)
    m.to_csv(OUT/"market_support_error_association.csv",index=False,float_format="%.7f")
    # Fold-level MAE by support quartile for the two most interpretable definitions.
    bins=[]
    for (protocol,fold),g in d.groupby(["protocol","fold"]):
        for feature in ["n_model_age2_price25_km2x","nn5_median_distance"]:
            rank=g[feature].rank(method="first")
            qbin=pd.qcut(rank,4,labels=False,duplicates="drop")
            for b,sub in g.assign(_q=qbin).groupby("_q"):
                bins.append({"protocol":protocol,"fold":fold,"feature":feature,"quartile":int(b)+1,
                    "n":len(sub),"support_median":float(sub[feature].median()),
                    "baseline_mae":float(sub.abs_error.mean()),
                    "signed_error_median":float(sub.signed_error.median())})
    pd.DataFrame(bins).to_csv(OUT/"market_support_error_quartiles.csv",index=False,float_format="%.7f")
    print("OOF support/error association (partial controls: baseline prediction, expected net-price gap, age, km missing, price_firm)")
    print(m.to_string(index=False))
    print("Fold-level error by comparable-count quartile")
    print(pd.DataFrame(bins).query("feature=='n_model_age2_price25_km2x'").groupby(["protocol","quartile"]).agg(
        n=("n","sum"),support_median=("support_median","median"),baseline_mae=("baseline_mae","mean")).to_string())


if __name__ == "__main__":
    main()
