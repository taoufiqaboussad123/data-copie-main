"""P8: two small, fold-matched architecture prototypes; no submission outputs."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from sklearn.linear_model import QuantileRegressor
from research.campagne_01 import validation as val

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SEED=537031
N_TREES=250
QRF_MIN_LEAF=12
QR_ALPHA=0.01


def get_reference():
    z=np.load(ROOT/"research/campagne_p7/density_integration_reference.npz")
    return {int(i):(int(f),float(p)) for i,f,p in zip(z["idx"],z["fold"],z["reference"])}


def raw_features(df):
    x=val.normalized(df,"deux")
    drop={"id","discount","n_messages","seller_id"}
    return x[[c for c in x.columns if c not in drop]].copy()


def forest_matrix(train,apply):
    a,b=raw_features(train),raw_features(apply)
    cats=list(a.select_dtypes(include=["object","string","category"]).columns)
    nums=[c for c in a.columns if c not in cats]
    prep=ColumnTransformer([
        ("num",SimpleImputer(strategy="median",add_indicator=True),nums),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="constant",fill_value="__MISSING__")),
                         ("onehot",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=8))]),cats),
    ],sparse_threshold=0.3)
    return prep.fit_transform(a),prep.transform(b)


def qrf_predict(model,x_train,x_valid,y_train):
    """Meinshausen-style forest weights, then the weighted conditional median."""
    tr_leaf=model.apply(x_train)
    va_leaf=model.apply(x_valid)
    n=len(y_train);trees=tr_leaf.shape[1]
    lookups=[]
    for t in range(trees):
        groups={}
        for i,l in enumerate(tr_leaf[:,t]):
            groups.setdefault(int(l),[]).append(i)
        lookups.append({k:np.asarray(v,dtype=np.int32) for k,v in groups.items()})
    sort_y=np.argsort(y_train)
    y_sorted=y_train[sort_y]
    n_valid=x_valid.shape[0]
    out=np.empty(n_valid,float)
    for r in range(n_valid):
        weights=np.zeros(n,float)
        for t in range(trees):
            ids=lookups[t][int(va_leaf[r,t])]
            weights[ids]+=1.0/(trees*len(ids))
        cumulative=np.cumsum(weights[sort_y])
        out[r]=y_sorted[min(np.searchsorted(cumulative,.5,side="left"),n-1)]
    return out


def train_qrf(train,valid,seed):
    y=train.discount.to_numpy(float)
    fit=train.price_firm.eq(0).to_numpy()
    xtr,xva=forest_matrix(train.loc[fit],valid)
    forest=RandomForestRegressor(n_estimators=N_TREES,min_samples_leaf=QRF_MIN_LEAF,
        max_features=.5,n_jobs=4,random_state=seed,bootstrap=True)
    forest.fit(xtr,y[fit])
    p=qrf_predict(forest,xtr,xva,y[fit])
    p[valid.price_firm.eq(1).to_numpy()]=0.0
    return np.clip(p,0,100)


def econ_frame(df):
    x=val.normalized(df,"deux")
    x=x.copy()
    x["vehicle_age"]=(2026-x.reg_year).clip(lower=0)
    x["log_asking_price"]=np.log1p(x.price_mad.clip(lower=0))
    x["log_km"]=np.log1p(x.km.clip(lower=0))
    x["km_missing"]=x.km.isna().astype(float)
    smooth=["vehicle_age","log_asking_price","log_km","engine_l"]
    cats=["make","model","fuel","gearbox","body_type","seller_type","service_history","origin","city"]
    linear=["fiscal_power","first_owner","seller_n_ads","seller_since_months","n_photos",
            "desc_length","title_length","phone_verified","km_missing"]
    return x,smooth,cats,linear


def train_economic_ratio(train,valid,seed):
    xtr,smooth,cats,linear=econ_frame(train)
    xva,_,_,_=econ_frame(valid)
    fit=train.price_firm.eq(0).to_numpy()
    transform=ColumnTransformer([
        ("smooth",Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),
                             ("spline",SplineTransformer(n_knots=4,degree=2,knots="quantile",include_bias=False))]),smooth),
        ("linear",SimpleImputer(strategy="median",add_indicator=True),linear),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="constant",fill_value="__MISSING__")),
                         ("onehot",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=12))]),cats),
    ],sparse_threshold=0.3)
    a=transform.fit_transform(xtr.loc[fit]);b=transform.transform(xva)
    y=train.discount.to_numpy(float)[fit]
    # log(final/asking) is the economic retention ratio. It is monotone in
    # discount; the conditional median maps back to a median discount.
    z=np.log1p(-np.clip(y,0,99.9)/100.0)
    model=QuantileRegressor(quantile=.5,alpha=QR_ALPHA,solver="highs")
    model.fit(a,z)
    zpred=model.predict(b)
    p=100.0*(1.0-np.exp(np.clip(zpred,-20,0)))
    p[valid.price_firm.eq(1).to_numpy()]=0.0
    return np.clip(p,0,100)


def main():
    name="p8_architectures"
    val.protocols[name]=(SEED,False)
    reference=get_reference()
    all_rows=[];all_idx=[];all_preds={"decote_net":[],"qrf":[],"economic_log_ratio":[]};fold_ids=[]
    started=time.perf_counter()
    for fold,(itr,iva) in enumerate(val.partitions(name)[:2],1):
        assert all(reference[int(i)][0]==fold for i in iva)
        tr=val.T.iloc[itr].copy();va=val.T.iloc[iva].copy()
        pbase=np.array([reference[int(i)][1] for i in iva])
        fold_start=time.perf_counter()
        pq=train_qrf(tr,va,SEED+fold)
        qrf_seconds=time.perf_counter()-fold_start
        fold_start=time.perf_counter()
        pe=train_economic_ratio(tr,va,SEED+100+fold)
        econ_seconds=time.perf_counter()-fold_start
        y=va.discount.to_numpy(float)
        ids=np.asarray(iva,int)
        for namep,p in [("decote_net",pbase),("qrf",pq),("economic_log_ratio",pe)]:
            all_preds[namep].append(p)
        fold_ids.append(np.full(len(iva),fold,int));all_idx.append(ids)
        for model,p,sec in [("decote_net",pbase,0.),("qrf",pq,qrf_seconds),
                            ("economic_log_ratio",pe,econ_seconds)]:
            all_rows.append({"seed":SEED,"fold":fold,"model":model,"n":len(iva),
                "mae":float(np.mean(np.abs(y-p))),"signed_bias_diagnostic_only":float(np.mean(y-p)),
                "seconds":sec})
        print({"fold":fold,"baseline_mae":float(np.mean(np.abs(y-pbase))),
            "qrf_mae":float(np.mean(np.abs(y-pq))),"economic_log_ratio_mae":float(np.mean(np.abs(y-pe))),
            "qrf_seconds":qrf_seconds,"economic_seconds":econ_seconds,
            "elapsed_total":time.perf_counter()-started},flush=True)
    idx=np.concatenate(all_idx);fold=np.concatenate(fold_ids)
    out={"idx":idx,"fold":fold}
    for k,v in all_preds.items():out[k]=np.concatenate(v)
    np.savez_compressed(OUT/"prototype_oof_predictions.npz",**out)
    pd.DataFrame(all_rows).to_csv(OUT/"prototype_fold_scores.csv",index=False,float_format="%.8f")
    summary={"protocol":"KFold seed 537031, folds 1 and 2",
        "reserved_partitions_used":[],"official_data_only":True,"external_or_pretrained":False,
        "n_messages_used":False,"submission_modified":False,"candidate_models":[
            {"name":"QRF empirical leaf-weighted conditional median","trees":N_TREES,
             "min_samples_leaf":QRF_MIN_LEAF,"max_features":.5},
            {"name":"semi-parametric log final/asking price ratio median","target":"log(1-discount/100)",
             "spline_knots":4,"spline_degree":2,"quantile_alpha":QR_ALPHA,"rare_category_min_count":12}],
        "fit_transformers_inside_outer_fold":True,"total_elapsed_seconds":time.perf_counter()-started}
    (OUT/"prototype_run.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("FOLD SCORES")
    print(pd.DataFrame(all_rows).to_string(index=False))
    print("TOTAL ELAPSED",summary["total_elapsed_seconds"],flush=True)


if __name__=="__main__":main()
