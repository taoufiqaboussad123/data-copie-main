"""P6 screen: seller/gap/completeness interactions in nested residual correction."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from research.campagne_01 import validation as val, decote as dec, temoin
from research.campagne_01.distribution import inner_splits
from kit.research_missingness_local_20261213 import RESIDUAL_PARAMS

OUT=Path(__file__).resolve().parent
SEED=424242
RESERVED=(8173,9029)
EXTRA=["seller_dealer","log_seller_ads","log_seller_tenure","seller_verified",
       "km_missing","version_missing","gap_x_dealer","gap_x_km_missing",
       "gap_x_old","gap_x_log_price"]
FEATURES=list(val.cols)+["marge_aux","base_oof_prediction"]+EXTRA


def add_context(meta, raw):
    d=meta.copy()
    dealer=raw.seller_type.eq("dealer").to_numpy(float)
    gap=d.marge_aux.to_numpy(float)
    km_missing=raw.km.isna().to_numpy(float)
    old=raw.reg_year.le(2011).to_numpy(float)
    price=pd.to_numeric(raw.price_mad,errors="coerce").to_numpy(float)
    price=np.where(price<1000,price*1000,price)
    d["seller_dealer"]=dealer
    d["log_seller_ads"]=np.log1p(pd.to_numeric(raw.seller_n_ads,errors="coerce").fillna(0).clip(lower=0).to_numpy(float))
    d["log_seller_tenure"]=np.log1p(pd.to_numeric(raw.seller_since_months,errors="coerce").fillna(0).clip(lower=0).to_numpy(float))
    d["seller_verified"]=pd.to_numeric(raw.phone_verified,errors="coerce").fillna(0).to_numpy(float)
    d["km_missing"]=km_missing
    d["version_missing"]=raw.version.isna().to_numpy(float)
    d["gap_x_dealer"]=gap*dealer
    d["gap_x_km_missing"]=gap*km_missing
    d["gap_x_old"]=gap*old
    d["gap_x_log_price"]=gap*np.log1p(price)
    return d


def compare(p,fold,itr,iva):
    seed,grouped=val.protocols[p]
    tr,va=val.T.iloc[itr],val.T.iloc[iva]
    ix=np.flatnonzero(tr.price_firm.eq(0))
    inner=inner_splits(tr.iloc[ix],seed+707+fold,grouped,3)
    sub=[(ix[a],ix[b]) for a,b in inner]
    parts=[]; base_outer=None; xv=None
    for j,(aa,bb) in enumerate([(None,None)]+sub):
        outer=j==0
        train,valid=(tr,va) if outer else (tr.iloc[aa],tr.iloc[bb])
        rs=seed+100*fold if outer else seed+10000*fold+j-1
        x,b=val.features(train,valid,"deux",rs,grouped,not outer)
        x["marge_aux"],b["marge_aux"],_=dec.ridge(train,valid,rs+37,grouped,5 if outer else 3,affiche=False)
        ai,bi=val.prep_dense(x,b)
        m=val.HGB(**dict(val.HGB_PARAMS,random_state=seed+fold if outer else seed+fold*1000+j-1))
        flex=train.price_firm.eq(0).to_numpy()
        m.fit(ai[flex],train.discount.to_numpy()[flex])
        pred=np.maximum(0,m.predict(bi))
        if outer:
            pred[va.price_firm.eq(1).to_numpy()]=0
            base_outer=pred
            xv=add_context(b,val.T.iloc[iva])
            xv["base_oof_prediction"]=base_outer
        else:
            meta=b[val.cols+["marge_aux"]].copy()
            meta["base_oof_prediction"]=pred
            meta=add_context(meta,valid)
            meta.index=bb
            parts.append(meta)
    xmeta=pd.concat(parts).sort_index()
    assert np.array_equal(xmeta.index,ix)
    # Reference correction uses the unchanged P3 feature columns and parameters.
    base_ref=val.correction(xmeta[val.cols+["base_oof_prediction"]],xv,val.Y[itr[ix]],base_outer,seed+fold)
    # Assert this paired runner reproduces the archived P6 screen baseline exactly.
    with np.load(OUT/"screen_seller_volatility_predictions.npz") as z:
        allidx=z["idx"]
        saved=z["baseline"]
        loc=np.isin(allidx,iva)
        saved_fold=saved[loc]
        idx_fold=allidx[loc]
        order=np.argsort(idx_fold)
        assert np.array_equal(idx_fold[order],iva)
        assert np.max(np.abs(saved_fold[order]-base_ref))<1e-10
    model=HistGradientBoostingRegressor(**dict(RESIDUAL_PARAMS,random_state=seed+fold))
    model.fit(xmeta[FEATURES],val.Y[itr[ix]]-xmeta.base_oof_prediction.to_numpy())
    candidate=base_outer.copy()
    mask=xv.price_firm.eq(0).to_numpy()
    candidate[mask]=np.maximum(0,base_outer[mask]+model.predict(xv.loc[mask,FEATURES]))
    return base_ref,candidate


def run():
    name="p6_screen"
    val.protocols[name]=(SEED,False)
    rows=[]; indices=[]; candidates=[]
    for fold,(itr,iva) in enumerate(val.partitions(name)[:2],1):
        original=val.T.loc[iva,"discount"].copy(); yback=val.Y
        val.Y=temoin.Y=dec.Y=yback.copy(); val.T.loc[iva,"discount"]=np.nan; val.Y[iva]=np.nan
        try:
            start=time.perf_counter(); ref,cand=compare(name,fold,itr,iva); elapsed=time.perf_counter()-start
            truth=original.to_numpy(float)
            row=dict(seed=SEED,fold=fold,n=len(iva),mae_decote_net=float(np.mean(np.abs(truth-ref))),
                mae_conditional_residual=float(np.mean(np.abs(truth-cand))),
                gain=float(np.mean(np.abs(truth-ref))-np.mean(np.abs(truth-cand))),seconds=elapsed,
                missing_km=int(val.T.iloc[iva].km.isna().sum()))
            rows.append(row);indices.append(iva);candidates.append(cand);print(row,flush=True)
        finally:
            val.T.loc[iva,"discount"]=original;val.Y=temoin.Y=dec.Y=yback
    pd.DataFrame(rows).to_csv(OUT/"screen_conditional_residual.csv",index=False,float_format="%.10f")
    with (OUT/"screen_conditional_residual_predictions.npz").open("wb") as f:
        np.savez_compressed(f,idx=np.concatenate(indices),candidate=np.concatenate(candidates))
    info={"experiment":"seller × price-value-gap × completeness residual correction",
          "development_seed":SEED,"screen_folds":[1,2],"reserved_confirmation_seeds":list(RESERVED),
          "same_decote_net_outer_base_and_folds":True,"nested_residual_correction":True,
          "external_data":False,"pretrained_models":False,"n_messages_used":False,
          "fifth_submission_modified":False}
    (OUT/"screen_conditional_residual.json").write_text(json.dumps(info,indent=2),encoding="utf8")


if __name__=="__main__": run()
