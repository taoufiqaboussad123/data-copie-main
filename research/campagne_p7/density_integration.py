"""Nested two-fold screen: add target-free support features to decote_net."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from research.campagne_01 import validation as val, decote as dec, temoin
from research.campagne_01.distribution import inner_splits
from research.campagne_p7.market_support import support
from kit.research_missingness_local_20261213 import HGB_PARAMS, RESIDUAL_PARAMS

OUT=Path(__file__).resolve().parent
SEED=537031
RESERVED=(8173,9029)
FEATURES=["log_model_age_price_km_support","nearest5_distance"]
META_FEATURES=list(val.cols)+FEATURES+["base_oof_prediction"]


def add_support(x,b,fit_raw,apply_raw):
    a=support(fit_raw,fit_raw,exclude_self=True)
    z=support(fit_raw,apply_raw,exclude_self=False)
    # Count is log-transformed because the empirical distribution is long-tailed.
    x[FEATURES[0]]=np.log1p(a.n_model_age2_price25_km2x.to_numpy(float))
    b[FEATURES[0]]=np.log1p(z.n_model_age2_price25_km2x.to_numpy(float))
    x[FEATURES[1]]=a.nn5_median_distance.to_numpy(float)
    b[FEATURES[1]]=z.nn5_median_distance.to_numpy(float)
    return x,b


def candidate(tr,va,fold,seed,grp):
    ix=np.flatnonzero(tr.price_firm.eq(0).to_numpy())
    # Outer fit and held-out predictions.
    x,b=val.features(tr,va,"deux",seed+100*fold,grp,False)
    x,b=add_support(x,b,tr,va)
    x["marge_aux"],b["marge_aux"],_=dec.ridge(tr,va,seed+100*fold+37,grp,5,affiche=False)
    a,bb=val.prep_dense(x,b)
    hgb=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=seed+fold))
    hgb.fit(a[ix],val.Y[tr.index.to_numpy()[ix]])
    outer=np.maximum(0,hgb.predict(bb))
    outer[va.price_firm.eq(1).to_numpy()]=0
    # OOF base predictions within the outer training rows for the residual arm.
    inner=inner_splits(tr.iloc[ix],seed+707+fold,grp,3)
    parts=[]
    for j,(ia,ib) in enumerate(inner):
        tri=tr.iloc[ix[ia]]; hoi=tr.iloc[ix[ib]]
        rs=seed+10000*fold+j
        xf,xv=val.features(tri,hoi,"deux",rs,grp,True)
        xf,xv=add_support(xf,xv,tri,hoi)
        xf["marge_aux"],xv["marge_aux"],_=dec.ridge(tri,hoi,rs+37,grp,3,affiche=False)
        ai,bi=val.prep_dense(xf,xv)
        m=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=seed+1000*fold+j))
        m.fit(ai,tri.discount.to_numpy(float))
        p=np.maximum(0,m.predict(bi))
        meta=xv[val.cols+["marge_aux"]+FEATURES].copy()
        meta["base_oof_prediction"]=p
        meta.index=ix[ib]
        parts.append(meta)
    meta=pd.concat(parts).sort_index()
    assert np.array_equal(meta.index.to_numpy(),ix)
    # The final correction targets the conditional median by minimizing absolute
    # error, and is fitted only on outer-training OOF residuals.
    residual_model=HistGradientBoostingRegressor(**dict(RESIDUAL_PARAMS,random_state=seed+fold))
    residual_model.fit(meta[META_FEATURES],tr.discount.to_numpy(float)[ix]-meta.base_oof_prediction.to_numpy())
    q=b[val.cols+["marge_aux"]+FEATURES].copy()
    q["base_oof_prediction"]=outer
    mask=va.price_firm.eq(0).to_numpy()
    outer[mask]=np.maximum(0,outer[mask]+residual_model.predict(q.loc[mask,META_FEATURES]))
    return outer


def main():
    name="p7_density"
    val.protocols[name]=(SEED,False)
    rows=[];ids=[];preds=[];refs=[];fold_ids=[]
    for fold,(itr,iva) in enumerate(val.partitions(name)[:2],1):
        original=val.T.loc[iva,"discount"].copy(); yback=val.Y.copy()
        val.Y=dec.Y=temoin.Y=yback.copy()
        val.T.loc[iva,"discount"]=np.nan;val.Y[iva]=np.nan
        try:
            tr,va=val.T.iloc[itr],val.T.iloc[iva]
            start=time.perf_counter()
            # Frozen original `decote_net` on exactly these outer rows.
            ref=dec.compare(name,fold,itr,iva,dec.ridge,("decote_net",))["decote_net"]
            sec_ref=time.perf_counter()-start
            start=time.perf_counter()
            cand=candidate(tr,va,fold,SEED,False)
            sec_cand=time.perf_counter()-start
            truth=original.to_numpy(float)
            row={"seed":SEED,"fold":fold,"n":len(iva),
                "mae_decote_net":float(np.mean(np.abs(truth-ref))),
                "mae_density":float(np.mean(np.abs(truth-cand))),
                "gain":float(np.mean(np.abs(truth-ref))-np.mean(np.abs(truth-cand))),
                "seconds_reference":sec_ref,"seconds_density":sec_cand,
                "reserved_seeds_used":False}
            rows.append(row);ids.append(iva);preds.append(cand);refs.append(ref)
            fold_ids.append(np.full(len(iva),fold,dtype=int))
            print(row,flush=True)
        finally:
            val.T.loc[iva,"discount"]=original
            val.Y=dec.Y=temoin.Y=yback
    pd.DataFrame(rows).to_csv(OUT/"density_integration_screen.csv",index=False,float_format="%.10f")
    np.savez_compressed(OUT/"density_integration_predictions.npz",idx=np.concatenate(ids),candidate=np.concatenate(preds))
    np.savez_compressed(OUT/"density_integration_reference.npz",idx=np.concatenate(ids),
        fold=np.concatenate(fold_ids),reference=np.concatenate(refs))
    meta={"experiment":"market support features integrated in decote_net HGB and nested residual median model",
        "seed":SEED,"screen_folds":[1,2],"reserved_seeds":list(RESERVED),
        "same_outer_partitions_and_frozen_comparator":True,"nested_residual_features":True,
        "support_target_free":True,"n_messages_used":False,"external_data":False,
        "pretrained_models":False,"submission_modified":False,"outer_folds":2,
        "candidate_outer_fits":2,"confirmation_run":False}
    (OUT/"density_integration_screen.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


if __name__=="__main__":main()
