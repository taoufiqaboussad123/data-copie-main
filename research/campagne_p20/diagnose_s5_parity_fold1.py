"""Trace exact S5 vs the two P20 auxiliary target arithmetic paths on fold 1."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from kit.data import DATA
from kit.research_missingness_local_20261213 import HGB_PARAMS, RESIDUAL_PARAMS, prep_dense
from research.campagne_01 import decote as dec, validation as val
from research.campagne_01.distribution import inner_splits
from research.campagne_p9 import run_lambda_screen as s5

OUT = Path(__file__).resolve().parent
SEED = 170319
FOLD = 1


def margin(train, query, seed, n, target_mode):
    z, w = dec.normalized(train, "deux"), dec.normalized(query, "deux")
    df, dq = dec.design(train), dec.design(query)
    price = z.price_mad.to_numpy(float)
    logp = np.log(price)
    disc = train.discount.to_numpy(float)
    if target_mode == "product":
        y = np.log(price * (1.0 - disc / 100.0))
    elif target_mode == "sum":
        y = logp + np.log1p(-disc / 100.0)
    else:
        raise ValueError(target_mode)
    oof = np.full(len(train), np.nan); ext=[]
    for ia, ib in inner_splits(train, seed, False, n):
        enc=DictVectorizer(); xa=enc.fit_transform([df[k] for k in ia])
        xq=enc.transform([df[k] for k in ib]+dq)
        m=Ridge(alpha=1.5,solver="lsqr",tol=1e-6).fit(xa,y[ia])
        pred=m.predict(xq); oof[ib]=pred[:len(ib)]; ext.append(pred[len(ib):])
    assert np.isfinite(oof).all()
    return logp-oof, np.log(w.price_mad.to_numpy(float))-np.mean(ext,axis=0)


def local_trace(tr, va, fold, target_mode):
    rs=SEED+100*fold
    xf,bf=val.features(tr,va,"deux",rs,False,False)
    mf,mv=margin(tr,va,rs+37,5,target_mode)
    xf=xf.copy();bf=bf.copy();xf["marge_aux"]=mf;bf["marge_aux"]=mv
    a,b=prep_dense(xf,bf)
    ix=np.flatnonzero(tr.price_firm.to_numpy()==0)
    m=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold))
    m.fit(a[ix],tr.discount.to_numpy(float)[ix])
    outer=np.maximum(0,m.predict(b));outer[va.price_firm.to_numpy()==1]=0.
    inner=inner_splits(tr.iloc[ix],SEED+707+fold,False,3)
    parts=[]; inner_base=np.full(len(ix),np.nan)
    for j,(ia,ib) in enumerate(inner):
        tri=tr.iloc[ix[ia]];hoi=tr.iloc[ix[ib]].copy();hoi["discount"]=np.nan
        rs2=SEED+10000*fold+j
        xfi,xvi=val.features(tri,hoi,"deux",rs2,False,True)
        afi,avi=margin(tri,hoi,rs2+37,3,target_mode)
        xfi=xfi.copy();xvi=xvi.copy();xfi["marge_aux"]=afi;xvi["marge_aux"]=avi
        ai,bi=prep_dense(xfi,xvi)
        mi=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold*1000+j))
        mi.fit(ai,tri.discount.to_numpy(float));ph=np.maximum(0,mi.predict(bi))
        inner_base[ib]=ph
        meta=xvi[val.cols].copy();meta["base_oof_prediction"]=ph;meta.index=ix[ib];parts.append(meta)
    meta=pd.concat(parts).sort_index();assert np.array_equal(meta.index.to_numpy(),ix)
    r=HistGradientBoostingRegressor(**RESIDUAL_PARAMS,random_state=SEED+fold)
    residual=tr.discount.to_numpy(float)[ix]-inner_base
    r.fit(meta,residual)
    q=bf[val.cols].copy();q["base_oof_prediction"]=outer
    corr=np.zeros(len(va));mask=va.price_firm.eq(0).to_numpy()
    corr[mask]=r.predict(q.loc[mask])
    final=outer.copy();final[mask]=np.maximum(0,outer[mask]+corr[mask])
    return {"train_aux":mf,"valid_aux":mv,"outer_matrix":b,"outer_base":outer,
            "inner_base":inner_base,"inner_residual":residual,"corrector_delta":corr,
            "final":final,"valid_ids":va.id.to_numpy()}


def main():
    t0=time.perf_counter(); df=pd.read_csv(DATA/"train.csv")
    splits=list(KFold(5,shuffle=True,random_state=SEED).split(df)); itr,iva=splits[0]
    tr=df.iloc[itr].copy(); truth=df.discount.iloc[iva].to_numpy(float)
    va=df.iloc[iva].copy();va["discount"]=np.nan
    canonical,_=s5.run_candidate(tr,va,itr,FOLD,SEED,False,1.0)
    exact=local_trace(tr,va,FOLD,"product")
    old=local_trace(tr,va,FOLD,"sum")
    metrics={}
    for name,obj in [("exact_product_vs_canonical",exact),("old_sum_vs_canonical",old)]:
        metrics[name]={
            "aux_train_max_abs_vs_exact":float(np.max(np.abs(obj["train_aux"]-exact["train_aux"]))),
            "aux_valid_max_abs_vs_exact":float(np.max(np.abs(obj["valid_aux"]-exact["valid_aux"]))),
            "outer_matrix_max_abs_vs_exact":float(np.max(np.abs(obj["outer_matrix"]-exact["outer_matrix"]))),
            "outer_base_max_abs_vs_product_target":float(np.max(np.abs(obj["outer_base"]-exact["outer_base"]))),
            "inner_base_max_abs_vs_exact":float(np.max(np.abs(obj["inner_base"]-exact["inner_base"]))),
            "inner_residual_max_abs_vs_exact":float(np.max(np.abs(obj["inner_residual"]-exact["inner_residual"]))),
            "corrector_delta_max_abs_vs_exact":float(np.max(np.abs(obj["corrector_delta"]-exact["corrector_delta"]))),
            "final_max_abs_vs_canonical":float(np.max(np.abs(obj["final"]-canonical))),
            "final_mae":float(np.mean(np.abs(truth-obj["final"]))),
        }
    metrics["canonical_vs_truth"]={"mae":float(np.mean(np.abs(truth-canonical))),
        "prediction_max_abs_vs_exact_product":float(np.max(np.abs(canonical-exact["final"])))}
    # Keep the numerical traces for audit only; never use fold 1 to select a variant.
    np.savez_compressed(OUT/"p20a_parity_fold1_trace.npz",canonical=canonical,
        exact_product=exact["final"],old_sum=old["final"],
        aux_train_exact=exact["train_aux"],aux_train_old=old["train_aux"],
        aux_valid_exact=exact["valid_aux"],aux_valid_old=old["valid_aux"],
        outer_base_exact=exact["outer_base"],outer_base_old=old["outer_base"],
        inner_base_exact=exact["inner_base"],inner_base_old=old["inner_base"],
        corrector_exact=exact["corrector_delta"],corrector_old=old["corrector_delta"])
    result={"fold":1,"seed":SEED,"n":len(iva),"diagnostic_only":True,
        "candidate_selection":False,"reserved_splits_used":[],"elapsed_seconds":time.perf_counter()-t0,
        "stages":metrics,"historical_hyperparameters_unchanged":True}
    (OUT/"p20a_parity_fold1_trace.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__": main()
