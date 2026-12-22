"""P18: regularized paired-difference learner with strict outer-fold pairing."""
from pathlib import Path
import hashlib, json, time
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from research.campagne_01 import validation as val, decote as dec

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SEED=947123
BOOT_SEED=18018
KEYS=["make","model","reg_year","engine_l","fuel","gearbox"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(raw):
    return dec.normalized(raw,"deux")


def valid_key_frame(raw):
    z=normalized(raw).copy()
    z["_row"] = raw.index.to_numpy()
    z["_seller"] = raw.seller_id.astype(str).to_numpy()
    z["_price"] = pd.to_numeric(z.price_mad,errors="coerce").to_numpy(float)
    z["_km"] = pd.to_numeric(z.km,errors="coerce").to_numpy(float)
    z["_logprice"] = np.log(np.maximum(z._price.to_numpy(float),1e-12))
    z["_dealer"] = raw.seller_type.eq("dealer").astype(float).to_numpy()
    hist=raw.service_history.fillna("__absent__").astype(str)
    z["_hist_yes"] = hist.eq("oui").astype(float).to_numpy()
    z["_hist_no"] = hist.eq("non").astype(float).to_numpy()
    for c in KEYS:
        z[c]=z[c].astype("string")
    good=z[KEYS].notna().all(axis=1)&z._km.notna()&z._price.gt(0)&raw.price_firm.eq(0).to_numpy()
    return z.loc[good].copy()


def pair_features(a,b):
    """Odd feature map: reversing a,b negates every component exactly."""
    lp=np.asarray(a["_logprice"],float)-np.asarray(b["_logprice"],float)
    km=(np.asarray(a["_km"],float)-np.asarray(b["_km"],float))/100000.0
    dealer=np.asarray(a["_dealer"],float)-np.asarray(b["_dealer"],float)
    hy=np.asarray(a["_hist_yes"],float)-np.asarray(b["_hist_yes"],float)
    hn=np.asarray(a["_hist_no"],float)-np.asarray(b["_hist_no"],float)
    return np.column_stack([lp,km,dealer,hy,hn,lp*np.abs(km),km*np.abs(lp)])


def generate_training_pairs(train):
    z=valid_key_frame(train)
    edge_i=[];edge_j=[]
    for _,group in z.groupby(KEYS,sort=False,dropna=False):
        ids=group.index.to_numpy()
        if len(ids)<2: continue
        # Consistent row-index orientation makes every unordered pair appear once.
        ids=np.sort(ids)
        q=normalized(train.loc[ids])
        km=q.km.to_numpy(float); price=q.price_mad.to_numpy(float)
        seller=train.loc[ids,"seller_id"].astype(str).to_numpy()
        for ia,ib in combinations(range(len(ids)),2):
            if seller[ia]==seller[ib] or abs(km[ia]-km[ib])>30000 or price[ia]==price[ib]:
                continue
            edge_i.append(ids[ia]);edge_j.append(ids[ib])
    if not edge_i: return z,np.empty((0,7)),np.empty(0),np.empty(0),np.empty((0,2),int)
    ei=np.asarray(edge_i,int);ej=np.asarray(edge_j,int)
    a=valid_key_frame(train).loc[ei];b=valid_key_frame(train).loc[ej]
    X=pair_features(a,b)
    y=train.discount
    dy=y.loc[ei].to_numpy(float)-y.loc[ej].to_numpy(float)
    deg=np.bincount(np.r_[ei,ej],minlength=len(train)).astype(float)
    w=.5*(1/np.maximum(deg[ei],1)+1/np.maximum(deg[ej],1))
    w/=w.mean()
    return z,X,dy,w,np.column_stack([ei,ej])


def fit_pair_model(train):
    z,X,dy,w,edges=generate_training_pairs(train)
    if len(dy)<10: return None,{"pairs":int(len(dy)),"unique_ads":0,"unique_models":0}
    scaler=StandardScaler(with_mean=False)
    xs=scaler.fit_transform(X,sample_weight=w)
    model=Ridge(alpha=10.0,fit_intercept=False,solver="lsqr",tol=1e-7)
    model.fit(xs,dy,sample_weight=w)
    degree=np.bincount(edges.ravel(),minlength=len(train))
    detail={"pairs":int(len(edges)),"unique_ads":int(np.unique(edges).size),
        "unique_models":int(z[KEYS].drop_duplicates().shape[0]),
        "degree_median_positive":float(np.median(degree[degree>0])) if np.any(degree>0) else 0.0,
        "degree_max":int(degree.max()) if len(degree) else 0}
    # Numerical symmetry check on every fitted pair.
    reverse=pair_features(z.loc[edges[:,1]],z.loc[edges[:,0]])
    forward=pair_features(z.loc[edges[:,0]],z.loc[edges[:,1]])
    sym=float(np.max(np.abs(model.predict(scaler.transform(forward))+model.predict(scaler.transform(reverse)))))
    detail["symmetry_max_abs_sum_pp"]=sym
    assert sym < 1e-9, sym
    beta=model.coef_/scaler.scale_
    detail["coefficients_original_feature_scale"]={
        "delta_log_price":float(beta[0]),"delta_km_per_100k":float(beta[1]),
        "delta_dealer":float(beta[2]),"delta_service_history_oui":float(beta[3]),
        "delta_service_history_non":float(beta[4]),
        "delta_log_price_x_abs_delta_km":float(beta[5]),
        "delta_km_x_abs_delta_log_price":float(beta[6])}
    return (z,scaler,model),detail


def predict_query(train,query,model_tuple):
    zq=valid_key_frame(query)
    ztr=valid_key_frame(train)
    output=np.full(len(query),np.nan)
    n_ads=np.zeros(len(query),int); n_sellers=np.zeros(len(query),int)
    if model_tuple is None: return output,n_ads,n_sellers
    _,scaler,model=model_tuple
    train_groups={k:g for k,g in ztr.groupby(KEYS,sort=False,dropna=False)}
    row_to_pos={int(idx):i for i,idx in enumerate(query.index)}
    for idx,q in zq.iterrows():
        pos=row_to_pos[int(idx)]
        key=tuple(q[k] for k in KEYS)
        g=train_groups.get(key)
        if g is None: continue
        dkm=np.abs(g._km.to_numpy(float)-float(q._km))
        ok=(dkm<=30000)&(g._seller.to_numpy()!=q._seller)&(g._price.to_numpy()!=q._price)
        refs=g.loc[ok]
        if refs.empty: continue
        n_ads[pos]=len(refs); n_sellers[pos]=refs._seller.nunique()
        # Reliability requires >=3 different seller identities, no threshold chosen on y.
        if n_sellers[pos]<3: continue
        qrep=pd.DataFrame({c:np.repeat(q[c],len(refs)) for c in refs.columns},index=refs.index)
        # Pair features are query minus anchor; oddness was checked at fit time.
        Xq=pair_features(qrep,refs)
        delta=model.predict(scaler.transform(Xq))
        kernel=np.maximum(0,1-dkm[ok]/30000.0)
        per_seller=pd.Series(refs._seller.to_numpy()).value_counts()
        seller_adjust=np.array([1/per_seller[s] for s in refs._seller])
        weights=kernel*seller_adjust
        if weights.sum()<=0: continue
        anchored=refs.discount.to_numpy(float)+delta
        output[pos]=max(0.0,float(np.average(anchored,weights=weights)))
    return output,n_ads,n_sellers


def main():
    val.protocols["p9_lambda"]=(SEED,False)
    train_path=ROOT/"data/train.csv"
    p9_path=ROOT/"research/campagne_p9/lambda12_oof_predictions.npz"
    p10_path=ROOT/"research/campagne_p10/rank2_full_oof_predictions.npz"
    assert sha(train_path)=="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"
    assert sha(p9_path)=="402af186c15c2b9ba83ff1a5d1b5904bd15a5e155d19eb6724513180b8c7f34c"
    assert sha(p10_path)=="7061b629abc63ac03aab5fad30675ad576bea708de4d491e290ab586a5db33d3"
    y=val.T.discount.to_numpy(float).copy()
    with np.load(p9_path) as z: i9,f9,p9=z["idx"],z["fold"],z["lambda1"]
    with np.load(p10_path) as z: i10,f10,p10=z["idx"],z["fold"],z["rank2"]
    assert np.array_equal(i9,i10) and np.array_equal(f9,f10)
    r5=np.full(5000,np.nan);r6=np.full(5000,np.nan);folds=np.full(5000,-1)
    r5[i9]=p9;r6[i9]=p10;folds[i9]=f9
    baseline=(r5+r6)/2
    assert abs(np.mean(np.abs(y-baseline))-3.1590342974982013)<1e-10

    p18=np.full(5000,np.nan);n_ads=np.zeros(5000,int);n_sellers=np.zeros(5000,int)
    fold_meta=[];t0=time.perf_counter()
    for fold,(itr,iva) in enumerate(val.partitions("p9_lambda"),1):
        assert np.all(folds[iva]==fold)
        original=val.T.loc[iva,"discount"].copy();yback=val.Y.copy()
        val.Y=yback.copy();val.T.loc[iva,"discount"]=np.nan;val.Y[iva]=np.nan
        try:
            tr,va=val.T.iloc[itr],val.T.iloc[iva]
            model,meta=fit_pair_model(tr)
            pred,na,ns=predict_query(tr,va,model)
            n_ads[iva]=na;n_sellers[iva]=ns
            reliable=(va.price_firm.eq(0).to_numpy()&(ns>=3)&np.isfinite(pred))
            pred_fold=np.full(len(va),np.nan);pred_fold[reliable]=pred[reliable]
            p18[iva]=np.where(reliable,pred_fold,baseline[iva])
            p18_integrated=np.where(reliable,.5*pred_fold+.5*baseline[iva],baseline[iva])
            truth=original.to_numpy(float)
            fold_meta.append({"fold":fold,"n_pairs":meta["pairs"],"unique_pair_ads":meta["unique_ads"],
                "coverage_n1":float(np.mean(na[va.price_firm.eq(0).to_numpy()]>=1)),
                "coverage_n3_sellers":float(np.mean(reliable[va.price_firm.eq(0).to_numpy()])),
                "mae_p12":float(np.mean(np.abs(truth-baseline[iva]))),
                "mae_p18_fallback":float(np.mean(np.abs(truth-p18[iva]))),
                "mae_blend_fallback":float(np.mean(np.abs(truth-p18_integrated))),
                "gain_p18":float(np.mean(np.abs(truth-baseline[iva])-np.abs(truth-p18[iva]))),
                "gain_blend":float(np.mean(np.abs(truth-baseline[iva])-np.abs(truth-p18_integrated))),
                "reliable_rows":int(reliable.sum()),"n_valid_fold":len(iva),
                "symmetry_max_abs_sum_pp":meta.get("symmetry_max_abs_sum_pp",np.nan),
                "coefficients_original_feature_scale":meta.get("coefficients_original_feature_scale",{}),
                "seconds_elapsed":time.perf_counter()-t0})
            print(json.dumps(fold_meta[-1]),flush=True)
        finally:
            val.T.loc[iva,"discount"]=original;val.Y=yback
    # The fallback makes p18 finite for every row. Firm listings remain P12.
    assert np.isfinite(p18).all()
    eligible=(val.T.price_firm.eq(0).to_numpy()&(n_sellers>=3)&np.isfinite(p18))
    integrated=np.where(eligible,.5*p18+.5*baseline,baseline)
    np.savez_compressed(OUT/"p18_oof_predictions.npz",idx=np.arange(5000),fold=folds,
        p12_s5=r5,p12_s6=r6,p12_blend=baseline,p18_fallback=p18,
        p18_integrated_50_50=integrated,n_comparable_ads=n_ads,n_comparable_sellers=n_sellers)

    df=val.T.copy();df["fold"]=folds
    models={"P12":baseline,"P18 seul + repli P12":p18,"P12/P18 50/50 + repli":integrated}
    seller=df.seller_id.astype(str).to_numpy();unique,codes=np.unique(seller,return_inverse=True)
    gains={k:np.abs(y-baseline)-np.abs(y-v) for k,v in models.items() if k!="P12"}
    rng=np.random.default_rng(BOOT_SEED);boots={k:np.empty(5000) for k in gains}
    for b in range(5000):
        w=np.bincount(rng.integers(0,len(unique),len(unique)),minlength=len(unique))[codes]
        for k,g in gains.items():boots[k][b]=np.sum(w*g)/w.sum()
    result={"baseline_mae":float(np.mean(np.abs(y-baseline))),"seed":SEED,"folds":5,
        "elapsed_seconds":time.perf_counter()-t0,"fold_results":fold_meta,"scores":{},
        "coverage":{"negotiable_ads":int(df.price_firm.eq(0).sum()),
            "reliable_at_least_3_distinct_sellers":int(eligible.sum()),
            "coverage_fraction_negotiable":float(eligible.sum()/max(1,df.price_firm.eq(0).sum())),
            "at_least_one_comparable":int(np.sum(df.price_firm.eq(0).to_numpy()&(n_ads>=1))),
            "at_least_one_fraction_negotiable":float(np.sum(df.price_firm.eq(0).to_numpy()&(n_ads>=1))/max(1,df.price_firm.eq(0).sum()))},
        "bootstrap_seed":BOOT_SEED,"bootstrap_reps":5000,"bootstrap_cluster":"seller_id",
        "reserved_splits_used":[],"test_data_used":False,"external_data":False,
        "pretrained_models":False,"submission_created":False,"alpha":10.0,"blend_weight_p18":0.5}
    for name,pred in models.items():
        loss=np.abs(y-pred);rec={"mae":float(loss.mean()),"gain_vs_p12":float(np.abs(y-baseline).mean()-loss.mean())}
        if name in boots:rec["gain_ci95_seller_bootstrap"]=[float(np.quantile(boots[name],.025)),float(np.quantile(boots[name],.975))]
        result["scores"][name]=rec
    rows=[]
    for f in range(1,6):
        m=folds==f
        for name,pred in models.items():
            rows.append({"fold":f,"model":name,"n":int(m.sum()),"mae":float(np.abs(y[m]-pred[m]).mean()),
                "gain_vs_p12":float(np.abs(y[m]-baseline[m]).mean()-np.abs(y[m]-pred[m]).mean()),
                "coverage_negotiable_at_least_3":float(np.mean(eligible[m][df.price_firm.eq(0).to_numpy()[m]]))})
    pd.DataFrame(rows).to_csv(OUT/"p18_fold_scores.csv",index=False,float_format="%.8f")
    pd.DataFrame(fold_meta).to_csv(OUT/"p18_fold_diagnostics.csv",index=False,float_format="%.8f")
    result["seconds_by_fold"]=[r["seconds_elapsed"] for r in fold_meta]
    (OUT/"p18_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=="__main__":main()
