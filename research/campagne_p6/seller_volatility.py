"""P6 paired screen: cross-fitted seller discount dispersion in residual correction.

Only official train.csv and the frozen decote_net recipe are used. The fifth
submission artifacts are read-only. Held-out outer targets are masked before
any fitting. Seller statistics are leave-one-out for correction-training rows.
"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from research.campagne_01 import validation as val, decote as dec, temoin
from research.campagne_01.distribution import inner_splits
from kit.research_missingness_local_20261213 import RESIDUAL_PARAMS

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = 424242
RESERVED_CONFIRMATION_SEEDS = (8173, 9029)
ALPHA = 10.0
P6_COLS = list(val.cols) + ["base_oof_prediction", "seller_log_sd", "seller_log_n"]


def seller_dispersion(fit, apply):
    """Shrunk per-seller SD of negotiable discounts, excluding each fit row itself."""
    fit_mask = fit.price_firm.eq(0).to_numpy()
    z = fit.loc[fit_mask, ["seller_id", "seller_type", "discount"]].copy()
    z["discount"] = pd.to_numeric(z.discount, errors="coerce")
    z = z.dropna(subset=["discount"])
    by_seller = z.groupby("seller_id", dropna=False).discount.agg(["count", "sum", lambda s: np.square(s).sum()])
    by_seller.columns = ["n", "s", "ss"]
    by_type = z.groupby("seller_type", dropna=False).discount.agg(["count", "sum", lambda s: np.square(s).sum()])
    by_type.columns = ["n", "s", "ss"]
    apply_is_fit = apply.index.isin(fit.index)
    out_sd, out_n = np.empty(len(apply)), np.empty(len(apply))
    for j, row in enumerate(apply[["seller_id", "seller_type"]].itertuples(index=False)):
        sid, typ = row
        own = bool(apply_is_fit[j] and apply.loc[apply.index[j], "price_firm"] == 0
                   and pd.notna(apply.loc[apply.index[j], "discount"]))
        srow = by_seller.loc[sid] if sid in by_seller.index else None
        n = int(srow["n"]) - int(own) if srow is not None else 0
        s = float(srow["s"]) - (float(apply.loc[apply.index[j], "discount"]) if own else 0.0) if srow is not None else 0.0
        ss = float(srow["ss"]) - (float(apply.loc[apply.index[j], "discount"])**2 if own else 0.0) if srow is not None else 0.0
        prow = by_type.loc[typ] if typ in by_type.index else None
        pn = int(prow["n"]) - int(own) if prow is not None else 0
        ps = float(prow["s"]) - (float(apply.loc[apply.index[j], "discount"]) if own else 0.0) if prow is not None else 0.0
        pss = float(prow["ss"]) - (float(apply.loc[apply.index[j], "discount"])**2 if own else 0.0) if prow is not None else 0.0
        prior = max((pss - ps * ps / max(pn, 1)) / max(pn - 1, 1), 0.0) if pn > 1 else float(z.discount.var())
        if n > 1:
            sample = max((ss - s*s/n) / (n-1), 0.0)
            var = ((n-1)*sample + ALPHA*prior) / ((n-1) + ALPHA)
        else:
            var = prior
        out_sd[j] = np.sqrt(max(var, 0.0))
        out_n[j] = n
    return pd.DataFrame({"seller_log_sd": np.log1p(out_sd), "seller_log_n": np.log1p(out_n)}, index=apply.index)


def p6_correction(x, b, y, base, seed):
    feats = P6_COLS
    model = HistGradientBoostingRegressor(**dict(RESIDUAL_PARAMS, random_state=seed))
    model.fit(x[feats], y - x.base_oof_prediction.to_numpy())
    out = base.copy()
    mask = b.price_firm.eq(0).to_numpy()
    q=b[val.cols].copy()
    q["base_oof_prediction"]=base
    q[["seller_log_sd","seller_log_n"]]=b[["seller_log_sd","seller_log_n"]].to_numpy()
    out[mask] = np.maximum(0.0, base[mask] + model.predict(q.loc[mask, feats]))
    return out


def paired_compare(p, fold, itr, iva):
    seed, grouped = val.protocols[p]
    tr, va = val.T.iloc[itr], val.T.iloc[iva]
    ix = np.flatnonzero(tr.price_firm.eq(0))
    inner = inner_splits(tr.iloc[ix], seed+707+fold, grouped, 3)
    sub = [(ix[a], ix[b]) for a, b in inner]
    parts=[]
    base_outer=None
    x_outer=None
    for j,(aa,bb) in enumerate([(None,None)]+sub):
        outer = j == 0
        train, valid = (tr,va) if outer else (tr.iloc[aa],tr.iloc[bb])
        rs = seed+100*fold if outer else seed+10000*fold+j-1
        x,b = val.features(train,valid,"deux",rs,grouped,not outer)
        x["marge_aux"],b["marge_aux"],_ = dec.ridge(train,valid,rs+37,grouped,5 if outer else 3,affiche=False)
        ai,bi=val.prep_dense(x,b)
        m=val.HGB(**dict(val.HGB_PARAMS,random_state=seed+fold if outer else seed+fold*1000+j-1))
        train_flex=train.price_firm.eq(0).to_numpy()
        m.fit(ai[train_flex],train.discount.to_numpy()[train_flex])
        pred=np.maximum(0.0,m.predict(bi))
        if outer:
            pred[va.price_firm.eq(1).to_numpy()]=0.0
            base_outer=pred
            x_outer=b.copy()
        else:
            meta=b[val.cols].copy()
            meta["base_oof_prediction"]=pred
            # This outer-train-only leave-one-out statistic is available at inference
            # from other training listings belonging to the same seller.
            meta[ ["seller_log_sd","seller_log_n"] ]=seller_dispersion(tr,valid).to_numpy()
            meta.index=bb
            parts.append(meta)
    xmeta=pd.concat(parts).sort_index()
    assert np.array_equal(xmeta.index,ix)
    # Exact original correction as the paired reference.
    baseline=val.correction(xmeta[val.cols+['base_oof_prediction']],x_outer,val.Y[itr[ix]],base_outer,seed+fold)
    # Same OOF target and base predictions; only adds seller dispersion/reliability.
    xv=x_outer.copy()
    xv[["seller_log_sd","seller_log_n"]]=seller_dispersion(tr,va).to_numpy()
    candidate=p6_correction(xmeta,xv,val.Y[itr[ix]],base_outer,seed+fold)
    return baseline,candidate


def run():
    protocol="p6_screen"
    val.protocols[protocol]=(SEED,False)
    folds=val.partitions(protocol)
    rows=[]
    saved_idx=[]; saved_base=[]; saved_candidate=[]
    for fold,(itr,iva) in enumerate(folds[:2],1):
        original=val.T.loc[iva,"discount"].copy()
        yback=val.Y
        val.Y=temoin.Y=dec.Y=yback.copy()
        val.T.loc[iva,"discount"]=np.nan
        val.Y[iva]=np.nan
        try:
            start=time.perf_counter()
            base,candidate=paired_compare(protocol,fold,itr,iva)
            elapsed=time.perf_counter()-start
            truth=original.to_numpy(float)
            mae_base=float(np.mean(np.abs(truth-base)))
            mae_candidate=float(np.mean(np.abs(truth-candidate)))
            row=dict(seed=SEED,fold=fold,n=len(iva),mae_decote_net=mae_base,
                mae_seller_dispersion=mae_candidate,gain=mae_base-mae_candidate,seconds=elapsed,
                missing_km=int(val.T.iloc[iva].km.isna().sum()),
                professional=int(val.T.iloc[iva].seller_type.eq("dealer").sum()))
            rows.append(row); saved_idx.append(iva); saved_base.append(base); saved_candidate.append(candidate)
            print(row,flush=True)
        finally:
            val.T.loc[iva,"discount"]=original
            val.Y=temoin.Y=dec.Y=yback
    pd.DataFrame(rows).to_csv(OUT/"screen_seller_volatility.csv",index=False,float_format="%.10f")
    with (OUT/"screen_seller_volatility_predictions.npz").open("wb") as f:
        np.savez_compressed(f,idx=np.concatenate(saved_idx),baseline=np.concatenate(saved_base),
            candidate=np.concatenate(saved_candidate))
    meta={"experiment":"leave-one-out, type-shrunk seller discount dispersion in nested residual correction",
          "development_seed":SEED,"screen_folds":[1,2],"reserved_confirmation_seeds":list(RESERVED_CONFIRMATION_SEEDS),
          "alpha_prior_degrees_of_freedom":ALPHA,"excluded_predictors":["id","discount as predictor","n_messages"],
          "external_data":False,"pretrained_models":False,"outer_screen_folds":2,
          "candidate_parameters":"frozen decote_net; same residual HGB parameters and seeds; adds log seller SD and log seller count",
          "p3_artifacts_modified":False,"submission5_artifacts_modified":False}
    (OUT/"screen_seller_volatility.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print("mean_gain",float(np.mean([x["gain"] for x in rows])),"screen_files",flush=True)


if __name__=="__main__":
    run()
