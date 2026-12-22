"""P9 strict two-fold screen changing only the Ridge auxiliary target exponent."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from research.campagne_01 import validation as val, decote as dec, temoin
from research.campagne_01.distribution import inner_splits
from kit.research_missingness_local_20261213 import HGB_PARAMS, RESIDUAL_PARAMS

OUT=Path(__file__).resolve().parent
SEED=947123
LAMBDAS=(1.0,1.5,2.0,3.0)
RESERVED=(8173,9029)


def ridge_lambda(tr,va,seed,grp,n,lam):
    """Same design, folds, alpha and solver as decote.ridge; only target changes."""
    if lam==1.0:
        a,b,value=dec.ridge(tr,va,seed,grp,n,affiche=False)
        return a,b,np.log(value)
    z,w=dec.normalized(tr,"deux"),dec.normalized(va,"deux")
    design_fit,design_va=dec.design(tr),dec.design(va)
    price_fit=z.price_mad.to_numpy(float)
    log_price_fit=np.log(price_fit)
    log_ret=np.log1p(-tr.discount.to_numpy(float)/100.0)
    target=log_price_fit+lam*log_ret
    oo=np.full(len(tr),np.nan); external=[]
    for ia,ib in inner_splits(tr,seed,grp,n):
        enc=DictVectorizer()
        a=enc.fit_transform([design_fit[k] for k in ia])
        hold=enc.transform([design_fit[k] for k in ib]+design_va)
        m=Ridge(alpha=1.5,solver="lsqr",tol=1e-6).fit(a,target[ia])
        pred=m.predict(hold)
        oo[ib]=pred[:len(ib)]
        external.append(pred[len(ib):])
    est=np.mean(external,axis=0)
    assert np.isfinite(oo).all()
    log_price_va=np.log(w.price_mad.to_numpy(float))
    return log_price_fit-oo,log_price_va-est,est


def run_candidate(tr,va,itr,fold,seed,grp,lam):
    # The price-gap and vehicle features are shared and unchanged by lambda.
    rs=seed+100*fold
    x,b=val.features(tr,va,"deux",rs,grp,False)
    x["marge_aux"],b["marge_aux"],aux_est=ridge_lambda(tr,va,rs+37,grp,5,lam)
    a,bb=val.prep_dense(x,b)
    ix=np.flatnonzero(tr.price_firm.to_numpy()==0)
    outer_model=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=seed+fold))
    outer_model.fit(a[ix],tr.discount.to_numpy(float)[ix])
    outer=np.maximum(0,outer_model.predict(bb))
    outer[va.price_firm.to_numpy()==1]=0.0

    # Strictly nested OOF base predictions train the unchanged residual median model.
    inner=inner_splits(tr.iloc[ix],seed+707+fold,grp,3)
    parts=[]
    for j,(ia,ib) in enumerate(inner):
        tri=tr.iloc[ix[ia]];hoi=tr.iloc[ix[ib]]
        inner_seed=seed+10000*fold+j
        xf,xv=val.features(tri,hoi,"deux",inner_seed,grp,True)
        xf["marge_aux"],xv["marge_aux"],_=ridge_lambda(tri,hoi,inner_seed+37,grp,3,lam)
        ai,bi=val.prep_dense(xf,xv)
        m=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=seed+fold*1000+j))
        m.fit(ai,tri.discount.to_numpy(float))
        pred=np.maximum(0,m.predict(bi))
        meta=xv[val.cols].copy()
        meta["base_oof_prediction"]=pred
        meta.index=ix[ib]
        parts.append(meta)
    meta=pd.concat(parts).sort_index()
    assert np.array_equal(meta.index.to_numpy(),ix)
    pred=val.correction(meta,b,tr.discount.to_numpy(float)[ix],outer,seed+fold)
    return pred,aux_est


def segment_masks(df):
    return {
        "all":np.ones(len(df),bool),
        "negotiable":df.price_firm.eq(0).to_numpy(),
        "firm":df.price_firm.eq(1).to_numpy(),
        "negotiable_dealer":(df.price_firm.eq(0)&df.seller_type.eq("dealer")).to_numpy(),
        "negotiable_private":(df.price_firm.eq(0)&df.seller_type.eq("private")).to_numpy(),
        "old_le_2011":df.reg_year.le(2011).to_numpy(),
        "recent_gt_2011":df.reg_year.gt(2011).to_numpy(),
        "km_missing":df.km.isna().to_numpy(),
        "km_observed":df.km.notna().to_numpy(),
    }


def main():
    name="p9_lambda"
    val.protocols[name]=(SEED,False)
    all_rows=[];all_ids=[];pred_store={};aux_store={};fold_store=[]
    start_all=time.perf_counter()
    for fold,(itr,iva) in enumerate(val.partitions(name)[:2],1):
        original=val.T.loc[iva,"discount"].copy();yback=val.Y.copy()
        val.Y=dec.Y=temoin.Y=yback.copy()
        val.T.loc[iva,"discount"]=np.nan;val.Y[iva]=np.nan
        try:
            tr,va=val.T.iloc[itr],val.T.iloc[iva]
            fold_preds={};fold_aux={};times={}
            for lam in LAMBDAS:
                t0=time.perf_counter()
                pp,aux=run_candidate(tr,va,itr,fold,SEED,False,lam)
                times[str(lam)]=time.perf_counter()-t0
                fold_preds[lam]=pp;fold_aux[lam]=aux
            # Assert the lambda=1 path reproduces the frozen current comparator.
            if fold==1:
                frozen=temoin.compare(name,fold,itr,iva,dec.ridge,dec.arms)["decote_net"]
                parity=float(np.max(np.abs(frozen-fold_preds[1.0])))
                assert parity<1e-9,parity
            else:
                parity=None
            truth=original.to_numpy(float)
            for lam in LAMBDAS:
                p=fold_preds[lam]
                for seg,mask in segment_masks(va).items():
                    if mask.any():
                        all_rows.append({"fold":fold,"lambda":lam,"segment":seg,"n":int(mask.sum()),
                            "mae":float(np.mean(np.abs(truth[mask]-p[mask]))),
                            "gain_vs_lambda1":float(np.mean(np.abs(truth[mask]-fold_preds[1.0][mask]))-
                                                     np.mean(np.abs(truth[mask]-p[mask]))),
                            "target_median":float(np.median(truth[mask])),
                            "prediction_median":float(np.median(p[mask])),
                            "median_error":float(np.median(truth[mask]-p[mask])),
                            "coverage_strict_below":float(np.mean(truth[mask]<p[mask])),
                            "coverage_below_equal":float(np.mean(truth[mask]<=p[mask]))})
                ztrue=(np.log(np.maximum(dec.normalized(va,"deux").price_mad.to_numpy(float),1e-12))+
                       lam*np.log1p(-truth/100.))
                aux_store.setdefault(lam,[]).append({"fold":fold,"truth_z":ztrue,"pred_z":fold_aux[lam]})
                if fold==1:
                    pass
                pred_store.setdefault(lam,[]).append(p)
            all_ids.append(np.asarray(iva,int));fold_store.append(np.full(len(iva),fold,int))
            print({"fold":fold,"mae":{str(l):float(np.mean(np.abs(truth-fold_preds[l]))) for l in LAMBDAS},
                   "seconds_by_lambda":times,"lambda1_parity_max_abs":parity,
                   "elapsed_total":time.perf_counter()-start_all},flush=True)
        finally:
            val.T.loc[iva,"discount"]=original
            val.Y=dec.Y=temoin.Y=yback
    ids=np.concatenate(all_ids);folds=np.concatenate(fold_store)
    pred_np={str(l):np.concatenate(pred_store[l]) for l in LAMBDAS}
    aux_np={}
    for l in LAMBDAS:
        aux_np[str(l)]=np.concatenate([a["pred_z"] for a in aux_store[l]])
    np.savez_compressed(OUT/"lambda_oof_predictions.npz",idx=ids,fold=folds,**pred_np,
                        **{"aux_z_"+k:v for k,v in aux_np.items()})
    pd.DataFrame(all_rows).to_csv(OUT/"lambda_segment_metrics.csv",index=False,float_format="%.8f")
    scores=pd.DataFrame(all_rows)
    global_scores=scores[scores.segment=="all"].copy()
    global_scores.to_csv(OUT/"lambda_fold_scores.csv",index=False,float_format="%.8f")
    # Auxiliary target quality is evaluated on held-out target values only after prediction.
    aux_rows=[]
    for lam in LAMBDAS:
        zt=np.concatenate([a["truth_z"] for a in aux_store[lam]])
        zp=aux_np[str(lam)]
        logp=np.log(np.maximum(dec.normalized(val.T.iloc[ids],"deux").price_mad.to_numpy(float),1e-12))
        truth_net=logp+np.log1p(-val.T.iloc[ids].discount.to_numpy(float)/100.)
        reconstructed_net=logp+(zp-logp)/lam
        aux_rows.append({"lambda":lam,"mae_aux_zlambda":float(np.mean(np.abs(zt-zp))),
            "rmse_aux_zlambda":float(np.sqrt(np.mean((zt-zp)**2))),
            "correlation_aux_zlambda":float(np.corrcoef(zt,zp)[0,1]),
            "mae_reconstructed_log_net":float(np.mean(np.abs(truth_net-reconstructed_net))),
            "rmse_reconstructed_log_net":float(np.sqrt(np.mean((truth_net-reconstructed_net)**2))),
            "correlation_reconstructed_log_net":float(np.corrcoef(truth_net,reconstructed_net)[0,1])})
    pd.DataFrame(aux_rows).to_csv(OUT/"lambda_auxiliary_metrics.csv",index=False,float_format="%.8f")
    meta={"experiment":"only Ridge auxiliary target changed to log(P)+lambda*log(1-discount/100)",
        "lambdas":list(LAMBDAS),"development_seed":SEED,"screen_folds":[1,2],
        "reserved_splits_used":[],"same_outer_and_inner_partitions":True,
        "baseline_lambda1_parity_fold1":True,"hgb_and_residual_params_unchanged":True,
        "all_transformers_fit_inside_fold":True,"official_data_only":True,
        "external_or_pretrained":False,"n_messages_used":False,"submission_modified":False,
        "elapsed_seconds":time.perf_counter()-start_all}
    (OUT/"lambda_screen.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("GLOBAL FOLD METRICS")
    print(global_scores[["fold","lambda","n","mae","gain_vs_lambda1"]].to_string(index=False))
    print("AUXILIARY TARGET METRICS")
    print(pd.DataFrame(aux_rows).to_string(index=False))
    print("TOTAL ELAPSED",meta["elapsed_seconds"],flush=True)


if __name__=="__main__":main()
