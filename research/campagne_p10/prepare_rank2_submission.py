"""Fit the P10 rank-2 candidate on official train and create a fresh CSV.

This script only creates local artifacts; it never calls Kaggle.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from research.campagne_01 import validation as val
from research.campagne_01.distribution import inner_splits
from research.campagne_p10.run_rank2_screen import ridge_factorized,RANK,N_ALS,LAMBDA_U,LAMBDA_V,LAMBDA_TIME
from kit.research_missingness_local_20261213 import HGB_PARAMS,RESIDUAL_PARAMS
from kit.data import DATA,SUBMISSIONS

ROOT=Path(__file__).resolve().parents[2]
SEED=947123
FINAL_FOLD=1
GROUPED=False
OUT=SUBMISSIONS/"submission_p10_rank2_decote_net_20261214.csv"
META=Path(__file__).resolve().parent/"submission_p10_rank2_metadata.json"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def main():
    for path in (OUT,META):
        if path.exists(): raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    train=pd.read_csv(DATA/"train.csv")
    test=pd.read_csv(DATA/"test.csv")
    sample=pd.read_csv(DATA/"sample_submission.csv")
    if len(train)!=5000 or len(test)!=3000: raise RuntimeError(f"Unexpected row counts: {len(train)}, {len(test)}")
    y=train.discount.to_numpy(float)
    fold=FINAL_FOLD; start=time.perf_counter()
    outer_seed=SEED+100*fold
    x,b=val.features(train,test,"deux",outer_seed,GROUPED,False)
    x["marge_aux"],b["marge_aux"],aux_log_net=ridge_factorized(
        train,test,outer_seed+37,GROUPED,5)
    a,bt=val.prep_dense(x,b)
    flexible=np.flatnonzero(train.price_firm.eq(0).to_numpy())
    base_model=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold))
    base_model.fit(a[flexible],y[flexible])
    base=np.maximum(0.,base_model.predict(bt))
    fixed=test.price_firm.eq(1).to_numpy()
    base[fixed]=0.

    parts=[]
    inner=inner_splits(train.iloc[flexible],SEED+707+fold,GROUPED,3)
    for j,(ia,ib) in enumerate(inner):
        tri=train.iloc[flexible[ia]]; hoi=train.iloc[flexible[ib]]
        rs=SEED+10000*fold+j
        xf,xv=val.features(tri,hoi,"deux",rs,GROUPED,True)
        xf["marge_aux"],xv["marge_aux"],_=ridge_factorized(tri,hoi,rs+37,GROUPED,3)
        ai,bi=val.prep_dense(xf,xv)
        model=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold*1000+j))
        model.fit(ai,tri.discount.to_numpy(float))
        p=np.maximum(0.,model.predict(bi))
        meta=xv[val.cols].copy(); meta["base_oof_prediction"]=p; meta.index=flexible[ib]
        parts.append(meta)
    meta=pd.concat(parts).sort_index()
    if not np.array_equal(meta.index.to_numpy(),flexible):
        raise RuntimeError("Nested OOF residual rows do not cover every negotiable ad exactly once")
    residual_model=HistGradientBoostingRegressor(**RESIDUAL_PARAMS,random_state=SEED+fold)
    residual_model.fit(meta,y[flexible]-meta.base_oof_prediction.to_numpy(float))
    pred=base.copy()
    negotiable=~fixed
    val_meta=b[val.cols].copy(); val_meta["base_oof_prediction"]=base
    pred[negotiable]=np.maximum(0.,base[negotiable]+residual_model.predict(val_meta.loc[negotiable]))
    if not np.isfinite(pred).all(): raise RuntimeError("Predictions contain NaN or infinity")
    if np.any(pred<0) or np.any(pred>100): raise RuntimeError("Predictions outside [0, 100]")
    if not np.all(pred[fixed]==0): raise RuntimeError("Fixed-price ads must receive exactly zero")

    # Align to sample_submission order, while explicitly checking a one-to-one ID match.
    if list(sample.columns)!=["id","discount"] or sample.id.duplicated().any():
        raise RuntimeError("Unexpected sample_submission schema or duplicate IDs")
    if set(sample.id)!=set(test.id) or test.id.duplicated().any():
        raise RuntimeError("sample_submission and test IDs do not match exactly")
    pred_by_id=pd.Series(pred,index=test.id)
    sub=pd.DataFrame({"id":sample.id,"discount":sample.id.map(pred_by_id)})
    if sub.discount.isna().any() or len(sub)!=3000: raise RuntimeError("Submission has missing predictions")
    sub.to_csv(OUT,index=False,float_format="%.12g")
    meta_obj={"candidate":"P10 rank-2 covariate-adjusted model-year factorization + decote_net",
        "validation_status":"non-conclusive; not a new best candidate",
        "twofold_mae":{"rank0":3.2313244727534896,"rank2":3.185667078650906,
                       "gain":0.04565739410258374},
        "fivefold_mae":{"rank0":3.1893656567376376,"rank2":3.1786906747003782,
                        "gain":0.010674982037259362,"seller_bootstrap_95pct_ci":[-0.01783454514101911,0.04006698198305989]},
        "factorization":{"rank":RANK,"als_iterations":N_ALS,"lambda_model":LAMBDA_U,
            "lambda_year":LAMBDA_V,"lambda_temporal":LAMBDA_TIME,"target":"log(price)+log(1-discount/100)"},
        "final_fit":{"seed":SEED,"fold_convention":FINAL_FOLD,"grouped":GROUPED,
            "ridge_aux_outer_folds":5,"residual_folds":3,"hgb_params":dict(HGB_PARAMS,random_state=SEED+FINAL_FOLD),
            "residual_params":dict(RESIDUAL_PARAMS,random_state=SEED+FINAL_FOLD)},
        "data":{"train_sha256":sha(DATA/"train.csv"),"test_sha256":sha(DATA/"test.csv"),
            "train_rows":len(train),"test_rows":len(test)},
        "submission":{"path":str(OUT.relative_to(ROOT)).replace("\\","/"),"sha256":sha(OUT),
            "rows":len(sub),"columns":list(sub.columns),"aligned_to_sample_submission_order":True,
            "min":float(sub.discount.min()),"max":float(sub.discount.max()),"mean":float(sub.discount.mean()),
            "missing":int(sub.discount.isna().sum()),"fixed_ads_zero":int(np.sum(fixed))},
        "aux_log_net_test_estimates":int(len(aux_log_net)),"elapsed_seconds":time.perf_counter()-start,
        "official_data_only":True,"external_data":False,"pretrained_models":False,"kaggle_upload_performed":False}
    META.write_text(json.dumps(meta_obj,indent=2),encoding="utf-8")
    print(json.dumps(meta_obj,indent=2),flush=True)

if __name__=="__main__": main()
