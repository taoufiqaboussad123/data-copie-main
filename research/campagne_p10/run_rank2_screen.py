"""P10 rank-2 covariate-adjusted model-year matrix factorization screen."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from research.campagne_01 import validation as val, decote as dec
from research.campagne_01.distribution import inner_splits
from kit.research_missingness_local_20261213 import HGB_PARAMS

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SEED=947123
NAME="p9_lambda"
RANK=2
N_ALS=24
LAMBDA_U=1.5
LAMBDA_V=1.5
LAMBDA_TIME=3.0


def covariate_design(t):
    return dec.design(t)


def labels(t):
    d=dec.normalized(t,"deux")
    p=d.price_mad.to_numpy(float)
    disc=t.discount.to_numpy(float)
    return np.log(p)+np.log1p(-disc/100.0)


def fit_ridge(a, ya, x_query):
    enc=DictVectorizer()
    xa=enc.fit_transform(a)
    xq=enc.transform(x_query)
    model=Ridge(alpha=1.5,solver="lsqr",tol=1e-6).fit(xa,ya)
    return model.predict(xq)


def keys_years(t):
    d=dec.normalized(t,"deux")
    keys=np.array([str(m)+"|"+str(x) for m,x in zip(d["make"],d["model"])],object)
    years=pd.to_numeric(d.reg_year,errors="coerce").to_numpy(float)
    return keys,years


def fit_factors(t, residual, seed):
    """Regularized ALS for residual ~= U(model) dot V(year), with smooth V."""
    keys,years=keys_years(t)
    good=np.isfinite(years)
    year_levels=np.unique(years[good])
    model_levels=np.unique(keys)
    mi={v:i for i,v in enumerate(model_levels)}
    yi={v:i for i,v in enumerate(year_levels)}
    mids=np.array([mi[k] for k in keys],int)
    yids=np.array([yi[y] if np.isfinite(y) else -1 for y in years],int)
    keep=yids>=0
    mids,yids,r=mids[keep],yids[keep],np.asarray(residual,float)[keep]
    rng=np.random.default_rng(seed)
    U=rng.normal(0,.25,(len(model_levels),RANK))
    V=rng.normal(0,.25,(len(year_levels),RANK))
    eye=np.eye(RANK)
    # Block normal equations for year effects, including adjacent-year smoothness.
    ny=len(year_levels)
    A=np.zeros((ny*RANK,ny*RANK)); rhs=np.zeros(ny*RANK)
    for j in range(ny):
        rows=(yids==j)
        if rows.any():
            uj=U[mids[rows]]
            A[j*RANK:(j+1)*RANK,j*RANK:(j+1)*RANK]+=uj.T@uj
            rhs[j*RANK:(j+1)*RANK]+=uj.T@r[rows]
        A[j*RANK:(j+1)*RANK,j*RANK:(j+1)*RANK]+=LAMBDA_V*eye
    for j in range(ny-1):
        gap=max(float(year_levels[j+1]-year_levels[j]),1.0)
        w=LAMBDA_TIME/gap
        sl=slice(j*RANK,(j+1)*RANK); sr=slice((j+1)*RANK,(j+2)*RANK)
        A[sl,sl]+=w*eye; A[sr,sr]+=w*eye; A[sl,sr]-=w*eye; A[sr,sl]-=w*eye
    # A few deterministic ALS updates suffice for this small rank and dataset.
    for _ in range(N_ALS):
        for j in range(len(model_levels)):
            rows=(mids==j)
            if rows.any():
                vj=V[yids[rows]]
                U[j]=np.linalg.solve(vj.T@vj+LAMBDA_U*eye,vj.T@r[rows])
            else:
                U[j]=0
        A.fill(0); rhs.fill(0)
        for j in range(ny):
            rows=(yids==j)
            sl=slice(j*RANK,(j+1)*RANK)
            if rows.any():
                uj=U[mids[rows]]
                A[sl,sl]+=uj.T@uj
                rhs[sl]+=uj.T@r[rows]
            A[sl,sl]+=LAMBDA_V*eye
        for j in range(ny-1):
            gap=max(float(year_levels[j+1]-year_levels[j]),1.0)
            w=LAMBDA_TIME/gap
            sl=slice(j*RANK,(j+1)*RANK); sr=slice((j+1)*RANK,(j+2)*RANK)
            A[sl,sl]+=w*eye; A[sr,sr]+=w*eye; A[sl,sr]-=w*eye; A[sr,sl]-=w*eye
        V=np.linalg.solve(A,rhs).reshape(ny,RANK)
    return model_levels,year_levels,U,V


def predict_factors(model, t):
    models,years,U,V=model
    mlookup={x:i for i,x in enumerate(models)}
    keys,query_year=keys_years(t)
    out=np.zeros(len(t))
    for i,(key,y) in enumerate(zip(keys,query_year)):
        j=mlookup.get(key)
        if j is None or not np.isfinite(y):
            continue
        if y<=years[0]: v=V[0]
        elif y>=years[-1]: v=V[-1]
        else:
            hi=int(np.searchsorted(years,y)); lo=hi-1
            w=(y-years[lo])/(years[hi]-years[lo])
            v=(1-w)*V[lo]+w*V[hi]
        out[i]=U[j]@v
    return out


def fit_factorized_once(train, query, seed, grp):
    """OOF Ridge residuals fit factors; query predictions use all train labels."""
    y=labels(train)
    xtr=covariate_design(train); xq=covariate_design(query)
    # Residuals for factor learning are strictly cross-fitted within this fit set.
    ridge_oof=np.full(len(train),np.nan)
    for j,(ia,ib) in enumerate(inner_splits(train,seed,grp,3)):
        ridge_oof[ib]=fit_ridge([xtr[k] for k in ia],y[ia],[xtr[k] for k in ib])
    assert np.isfinite(ridge_oof).all()
    factors=fit_factors(train,y-ridge_oof,seed+137)
    ridge_query=fit_ridge(xtr,y,xq)
    return ridge_query+predict_factors(factors,query)


def ridge_factorized(train, query, seed, grp, n):
    """Make auxiliary residual features OOF for train rows and external for query."""
    y=labels(train)
    xtr=covariate_design(train); xq=covariate_design(query)
    oof=np.full(len(train),np.nan); ext=[]
    for j,(ia,ib) in enumerate(inner_splits(train,seed,grp,n)):
        pred=fit_factorized_once(train.iloc[ia],pd.concat([train.iloc[ib],query]),seed+1009*j,grp)
        oof[ib]=pred[:len(ib)]
        ext.append(pred[len(ib):])
    assert np.isfinite(oof).all()
    estimate=np.mean(ext,axis=0)
    log_price_tr=np.log(dec.normalized(train,"deux").price_mad.to_numpy(float))
    log_price_q=np.log(dec.normalized(query,"deux").price_mad.to_numpy(float))
    return log_price_tr-oof,log_price_q-estimate,estimate


def run_candidate(tr,va,fold,seed,grp):
    rs=seed+100*fold
    x,b=val.features(tr,va,"deux",rs,grp,False)
    x["marge_aux"],b["marge_aux"],aux=ridge_factorized(tr,va,rs+37,grp,5)
    a,bb=val.prep_dense(x,b)
    ix=np.flatnonzero(tr.price_firm.to_numpy()==0)
    m=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=seed+fold))
    m.fit(a[ix],tr.discount.to_numpy(float)[ix])
    outer=np.maximum(0,m.predict(bb))
    outer[va.price_firm.to_numpy()==1]=0.
    parts=[]
    for j,(ia,ib) in enumerate(inner_splits(tr.iloc[ix],seed+707+fold,grp,3)):
        tri=tr.iloc[ix[ia]]; hoi=tr.iloc[ix[ib]]
        rs2=seed+10000*fold+j
        xf,xv=val.features(tri,hoi,"deux",rs2,grp,True)
        xf["marge_aux"],xv["marge_aux"],_=ridge_factorized(tri,hoi,rs2+37,grp,3)
        ai,bi=val.prep_dense(xf,xv)
        mi=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=seed+fold*1000+j))
        mi.fit(ai,tri.discount.to_numpy(float))
        pi=np.maximum(0,mi.predict(bi))
        q=xv[val.cols].copy(); q["base_oof_prediction"]=pi; q.index=ix[ib]
        parts.append(q)
    meta=pd.concat(parts).sort_index()
    assert np.array_equal(meta.index.to_numpy(),ix)
    pred=val.correction(meta,b,tr.discount.to_numpy(float)[ix],outer,seed+fold)
    return pred,aux


def masks(d):
    return {"all":np.ones(len(d),bool),"negotiable":d.price_firm.eq(0).to_numpy(),
        "firm":d.price_firm.eq(1).to_numpy(),
        "negotiable_dealer":(d.price_firm.eq(0)&d.seller_type.eq("dealer")).to_numpy(),
        "negotiable_private":(d.price_firm.eq(0)&d.seller_type.eq("private")).to_numpy(),
        "km_missing":d.km.isna().to_numpy(),"km_observed":d.km.notna().to_numpy()}


def bucket_counts(tr, va):
    tm,ty=keys_years(tr); vm,vy=keys_years(va)
    counts=pd.DataFrame({"model":tm,"year":ty}).groupby(["model","year"],dropna=False).size()
    c=np.array([counts.get((m,y),0) for m,y in zip(vm,vy)])
    return np.select([c==0,c<5],["absent","rare_1_4"],default="frequent_5plus"),c


def main():
    val.protocols[NAME]=(SEED,False)
    parity=json.loads((OUT/"baseline_parity_p9.json").read_text())
    assert parity["all_parity_checks_passed"] and [r["fold"] for r in parity["folds"]]==[1,2,3,4,5]
    with np.load(ROOT/"research/campagne_p9/lambda12_oof_predictions.npz") as z:
        reference={int(i):(int(f),float(p)) for i,f,p in zip(z["idx"],z["fold"],z["lambda1"])}
    rows=[]; auxiliary=[]; stored=[]; aux_stored=[]; baseline_aux_stored=[]; ids=[]; fold_ids=[]
    t0=time.perf_counter()
    for fold,(itr,iva) in enumerate(val.partitions(NAME),1):
        original=val.T.loc[iva,"discount"].copy(); yback=val.Y.copy()
        val.Y=dec.Y=yback.copy(); val.T.loc[iva,"discount"]=np.nan; val.Y[iva]=np.nan
        try:
            tr,va=val.T.iloc[itr],val.T.iloc[iva]
            # Reuse the saved lambda=1 OOF predictions only after exact parity checks.
            ref=np.array([reference[int(i)][1] for i in iva])
            assert all(reference[int(i)][0]==fold for i in iva)
            start=time.perf_counter()
            pred,aux=run_candidate(tr,va,fold,SEED,False)
            truth=original.to_numpy(float)
            # Auxiliary labels are used only after predictions have been frozen.
            log_price=np.log(dec.normalized(va,"deux").price_mad.to_numpy(float))
            ztrue=log_price+np.log1p(-truth/100.0)
            _,_,baseline_est=dec.ridge(tr,va,SEED+100*fold+37,False,5,affiche=False)
            baseline_aux=np.log(np.maximum(baseline_est,1e-12))
            bucket,count=bucket_counts(tr,va)
            for model_name,p in [("rank0_reference",ref),("rank2",pred)]:
                for seg,mask in masks(va).items():
                    if mask.any():
                        rows.append({"fold":fold,"model":model_name,"segment":seg,"n":int(mask.sum()),
                            "mae_discount":float(np.mean(np.abs(truth[mask]-p[mask]))),
                            "median_residual":float(np.median(truth[mask]-p[mask]))})
                for bname in ("absent","rare_1_4","frequent_5plus"):
                    mask=bucket==bname
                    if mask.any(): rows.append({"fold":fold,"model":model_name,"segment":"cell_"+bname,
                        "n":int(mask.sum()),"mae_discount":float(np.mean(np.abs(truth[mask]-p[mask]))),
                        "median_residual":float(np.median(truth[mask]-p[mask]))})
            aux_mae=float(np.mean(np.abs(ztrue-aux)))
            aux_rmse=float(np.sqrt(np.mean((ztrue-aux)**2)))
            auxiliary.append({"fold":fold,"n":len(va),"mae_log_net":aux_mae,"rmse_log_net":aux_rmse,
                "correlation_log_net":float(np.corrcoef(ztrue,aux)[0,1]),
                "n_absent_cells":int(np.sum(bucket=="absent")),"n_rare_cells":int(np.sum(bucket=="rare_1_4")),
                "n_frequent_cells":int(np.sum(bucket=="frequent_5plus")),"median_cell_count":float(np.median(count))})
            for bname in ("absent","rare_1_4","frequent_5plus"):
                mask=bucket==bname
                if mask.any():
                    auxiliary[-1]["rank2_mae_log_net_"+bname]=float(np.mean(np.abs(ztrue[mask]-aux[mask])))
                    auxiliary[-1]["rank0_mae_log_net_"+bname]=float(np.mean(np.abs(ztrue[mask]-baseline_aux[mask])))
            auxiliary[-1]["rank0_mae_log_net"]=float(np.mean(np.abs(ztrue-baseline_aux)))
            auxiliary[-1]["rank0_rmse_log_net"]=float(np.sqrt(np.mean((ztrue-baseline_aux)**2)))
            stored.append(pred); ids.append(iva); fold_ids.append(np.full(len(iva),fold))
            aux_stored.append(aux); baseline_aux_stored.append(baseline_aux)
            print({"fold":fold,"mae_rank0":float(np.mean(np.abs(truth-ref))),
                   "mae_rank2":float(np.mean(np.abs(truth-pred))),
                   "gain_rank2":float(np.mean(np.abs(truth-ref))-np.mean(np.abs(truth-pred))),
                   "aux_mae_log_net":aux_mae,"elapsed_fold_sec":time.perf_counter()-start,
                   "elapsed_total_sec":time.perf_counter()-t0},flush=True)
        finally:
            val.T.loc[iva,"discount"]=original; val.Y=dec.Y=yback
    pred=np.concatenate(stored); idx=np.concatenate(ids); folds=np.concatenate(fold_ids)
    aux_all=np.concatenate(aux_stored); aux0_all=np.concatenate(baseline_aux_stored)
    np.savez_compressed(OUT/"rank2_full_oof_predictions.npz",idx=idx,fold=folds,rank2=pred,
                        log_net_rank2=aux_all,log_net_rank0=aux0_all)
    pd.DataFrame(rows).to_csv(OUT/"rank2_full_segments.csv",index=False,float_format="%.8f")
    pd.DataFrame(auxiliary).to_csv(OUT/"rank2_full_auxiliary.csv",index=False,float_format="%.8f")
    summary=[]
    for fold in range(1,6):
        mask=folds==fold; truth=val.Y[idx[mask]]
        p0=np.array([reference[int(i)][1] for i in idx[mask]])
        p2=pred[mask]
        summary.append({"fold":fold,"n":int(mask.sum()),"mae_rank0":float(np.mean(np.abs(truth-p0))),
            "mae_rank2":float(np.mean(np.abs(truth-p2))),"gain_rank2":float(np.mean(np.abs(truth-p0))-np.mean(np.abs(truth-p2)))})
    y=val.Y[idx]
    p0=np.array([reference[int(i)][1] for i in idx])
    # Paired seller-cluster bootstrap of the MAE gain; no model is refit here.
    sellers=val.T.iloc[idx].seller_id.astype(str).to_numpy()
    uniq=np.unique(sellers); rng=np.random.default_rng(947123)
    grp_indices={g:np.flatnonzero(sellers==g) for g in uniq}
    boots=[]
    for _ in range(2000):
        draw=rng.choice(uniq,size=len(uniq),replace=True)
        pos=np.concatenate([grp_indices[g] for g in draw])
        boots.append(float(np.mean(np.abs(y[pos]-p0[pos]))-np.mean(np.abs(y[pos]-pred[pos]))))
    log_price_all=np.log(dec.normalized(val.T.iloc[idx],"deux").price_mad.to_numpy(float))
    ztrue_all=log_price_all+np.log1p(-y/100.)
    result={"experiment":"rank2 covariate-adjusted model-year residual factorization",
        "rank0_reference":"P9 lambda=1 frozen OOF predictions, parity verified on folds 1 through 5",
        "fold_scores":summary,"mae_rank0":float(np.mean(np.abs(y-p0))),"mae_rank2":float(np.mean(np.abs(y-pred))),
        "gain_rank2":float(np.mean(np.abs(y-p0))-np.mean(np.abs(y-pred))),
        "paired_mean_loss_change_rank2_minus_rank0":float(np.mean(np.abs(y-pred)-np.abs(y-p0))),
        "gain_bootstrap_seller_95pct_ci":[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))],
        "auxiliary_oof_metrics":{"rank0_mae_log_net":float(np.mean(np.abs(ztrue_all-aux0_all))),
            "rank2_mae_log_net":float(np.mean(np.abs(ztrue_all-aux_all))),
            "interpretation":"Predictive quality for observed log net price only; not evidence of intrinsic value recovery"},
        "auxiliary_fold_metrics":auxiliary,"als":{"iterations":N_ALS,"lambda_model":LAMBDA_U,
            "lambda_year":LAMBDA_V,"lambda_temporal":LAMBDA_TIME},
        "development_seed":SEED,"folds":[1,2,3,4,5],"reserved_splits_used":[],"external_data":False,
        "pretrained_model":False,"submission_modified":False,"elapsed_seconds":time.perf_counter()-t0}
    (OUT/"rank2_full_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("SUMMARY",json.dumps(result,indent=2),flush=True)

if __name__=="__main__": main()
