"""P19: estimate the display-price association of missing mileage, fold-safely."""
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd

from research.campagne_01 import validation as val, decote as dec
from research.campagne_01.distribution import inner_splits
from research.campagne_p9 import run_lambda_screen as s5
from research.campagne_p10 import run_rank2_screen as s6

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SEED=947123
BOOT_SEED=19019
ALPHA=8.0
MIN_MISSING=2
MIN_PRESENT=3
LEVELS=[
    ["make"], ["make","model"], ["make","model","reg_year"],
    ["make","model","reg_year","engine_l","fuel","gearbox"],
    ["make","model","reg_year","engine_l","fuel","gearbox","seller_type","price_firm"]]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prep(raw):
    z=dec.normalized(raw,"deux").copy()
    z["_logp"]=np.log(np.maximum(z.price_mad.to_numpy(float),1e-12))
    z["_missing"]=raw.km.isna().to_numpy()
    for c in {x for level in LEVELS for x in level}:
        z["_key_"+c]=z[c].astype("string").fillna("__NA__")
    return z


def estimate_display_delta(fit,apply):
    """Hierarchical, robust delta log-price (missing minus observed mileage)."""
    a=prep(fit);b=prep(apply)
    miss=a._missing.to_numpy(bool);lp=a._logp.to_numpy(float)
    n0=int(miss.sum());n1=int((~miss).sum())
    if n0>=MIN_MISSING and n1>=MIN_PRESENT:
        parent=float(np.median(lp[miss])-np.median(lp[~miss]))
    else:
        parent=0.0
    out=np.full(len(b),parent,float)
    for level in LEVELS:
        keycols=["_key_"+c for c in level]
        group_stats={}
        for key,g in a.groupby(keycols,dropna=False,sort=False):
            if not isinstance(key,tuple): key=(key,)
            gm=g._missing.to_numpy(bool);gprice=g._logp.to_numpy(float)
            nm=int(gm.sum());npres=int((~gm).sum())
            if nm<MIN_MISSING or npres<MIN_PRESENT: continue
            raw_delta=float(np.median(gprice[gm])-np.median(gprice[~gm]))
            neff=2*nm*npres/(nm+npres)
            weight=neff/(neff+ALPHA)
            group_stats[tuple(key)]=(raw_delta,weight)
        if not group_stats: continue
        for pos,(_,row) in enumerate(b.iterrows()):
            key=tuple(row[c] for c in keycols)
            stat=group_stats.get(key)
            if stat is not None:
                raw_delta,weight=stat
                out[pos]=(1-weight)*out[pos]+weight*raw_delta
    # Only missing-mileage rows receive the estimated display association.
    return out*b._missing.to_numpy(bool)


def crossfit_delta(fit,apply,seed,grouped,n_splits=3):
    train_delta=np.full(len(fit),np.nan)
    for j,(ia,ib) in enumerate(inner_splits(fit,seed,grouped,n_splits)):
        train_delta[ib]=estimate_display_delta(fit.iloc[ia],fit.iloc[ib])
    assert np.isfinite(train_delta).all()
    apply_delta=estimate_display_delta(fit,apply)
    return train_delta,apply_delta


def corr(a,b,mask):
    use=mask&np.isfinite(a)&np.isfinite(b)
    if use.sum()<3 or np.std(a[use])==0 or np.std(b[use])==0:return None
    return float(np.corrcoef(a[use],b[use])[0,1])


def main():
    val.protocols["p9_lambda"]=(SEED,False)
    train_path=ROOT/"data/train.csv"
    p9_path=ROOT/"research/campagne_p9/lambda12_oof_predictions.npz"
    p10_path=ROOT/"research/campagne_p10/rank2_full_oof_predictions.npz"
    assert sha(train_path)=="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"
    assert sha(p9_path)=="402af186c15c2b9ba83ff1a5d1b5904bd15a5e155d19eb6724513180b8c7f34c"
    assert sha(p10_path)=="7061b629abc63ac03aab5fad30675ad576bea708de4d491e290ab586a5db33d3"
    y=val.T.discount.to_numpy(float).copy()
    with np.load(p9_path) as z:i9,f9,p9=z["idx"],z["fold"],z["lambda1"]
    with np.load(p10_path) as z:i10,f10,p10,aux10=z["idx"],z["fold"],z["rank2"],z["log_net_rank2"]
    assert np.array_equal(i9,i10) and np.array_equal(f9,f10)
    s5ref=np.full(5000,np.nan);s6ref=np.full(5000,np.nan);baseline=np.full(5000,np.nan);folds=np.full(5000,-1);auxref=np.full(5000,np.nan)
    s5ref[i9]=p9;s6ref[i9]=p10;baseline[i9]=(p9+p10)/2;folds[i9]=f9;auxref[i10]=aux10
    assert abs(np.abs(y-baseline).mean()-3.1590342974982013)<1e-10

    orig_features=val.features;orig_ridge=dec.ridge;orig_ridge_factorized=s6.ridge_factorized
    capture={}
    def make_features(tr,va,mode,seed,grp,inside,add_feature):
        x,b=orig_features(tr,va,mode,seed,grp,inside)
        dt,dv=crossfit_delta(tr,va,seed,grp,3)
        if add_feature:
            x["km_missing_display_offset_oof"]=dt
            b["km_missing_display_offset_oof"]=dv
        if not inside:
            capture[tuple(va.index.to_numpy())]={"delta":dv.copy(),
                "market_gap":b["market_log_price_gap_oof"].to_numpy(float).copy()}
        return x,b

    preds={k:{"s5":np.full(5000,np.nan),"s6":np.full(5000,np.nan)} for k in ["B","C"]}
    foldrows=[];aux_checks=[];delta_oof=np.full(5000,np.nan);t0=time.perf_counter()
    try:
        for fold,(itr,iva) in enumerate(val.partitions("p9_lambda"),1):
            assert np.all(folds[iva]==fold)
            truth=val.T.loc[iva,"discount"].to_numpy(float).copy()
            target_series=val.T.loc[iva,"discount"].copy();yback=val.Y.copy()
            val.Y=yback.copy();val.T.loc[iva,"discount"]=np.nan;val.Y[iva]=np.nan
            try:
                tr,va=val.T.iloc[itr],val.T.iloc[iva]
                base_delta=estimate_display_delta(tr,va)
                delta_oof[iva]=base_delta
                missing=va.km.isna().to_numpy()
                # Configuration B: extra offset feature in the unchanged final learners.
                val.features=lambda *args,**kwargs: make_features(*args,**kwargs,add_feature=True)
                b5,_=s5.run_candidate(tr,va,itr,fold,SEED,False,1.0)
                b6,_=s6.run_candidate(tr,va,fold,SEED,False)
                preds["B"]["s5"][iva]=b5;preds["B"]["s6"][iva]=b6

                # Configuration C: shift only the auxiliary net-value gap by delta.
                val.features=lambda *args,**kwargs: make_features(*args,**kwargs,add_feature=False)
                def adjusted_ridge(a,b,seed,grp,n,*,affiche):
                    aa,bb,vv=orig_ridge(a,b,seed,grp,n,affiche=affiche)
                    if affiche:return aa,bb,vv
                    da,db=crossfit_delta(a,b,seed,grp,3)
                    return aa+da,bb+db,vv
                def adjusted_factorized(a,b,seed,grp,n):
                    aa,bb,vv=orig_ridge_factorized(a,b,seed,grp,n)
                    da,db=crossfit_delta(a,b,seed,grp,3)
                    return aa+da,bb+db,vv
                dec.ridge=adjusted_ridge;s6.ridge_factorized=adjusted_factorized
                c5,_=s5.run_candidate(tr,va,itr,fold,SEED,False,1.0)
                c6,_=s6.run_candidate(tr,va,fold,SEED,False)
                preds["C"]["s5"][iva]=c5;preds["C"]["s6"][iva]=c6

                # Capture the independently constructed external-fold offset and P12 gap.
                k=tuple(va.index.to_numpy())
                dd=capture[k]["delta"]
                assert np.allclose(dd,base_delta,atol=1e-12)
                aux_checks.append({"fold":fold,"n_missing":int(missing.sum()),
                    "corr_delta_market_log_price_gap_missing":corr(dd,capture[k]["market_gap"],missing),
                    "corr_delta_p12_rank2_log_net_missing":corr(dd,auxref[iva],missing),
                    "delta_missing_median":float(np.median(dd[missing])) if missing.any() else None,
                    "delta_missing_q25":float(np.quantile(dd[missing],.25)) if missing.any() else None,
                    "delta_missing_q75":float(np.quantile(dd[missing],.75)) if missing.any() else None,
                    "delta_missing_min":float(np.min(dd[missing])) if missing.any() else None,
                    "delta_missing_max":float(np.max(dd[missing])) if missing.any() else None})
                for config in ("B","C"):
                    pb=(preds[config]["s5"][iva]+preds[config]["s6"][iva])/2
                    foldrows.append({"fold":fold,"config":config,
                        "mae_s5":float(np.mean(np.abs(truth-preds[config]["s5"][iva]))),
                        "mae_s6":float(np.mean(np.abs(truth-preds[config]["s6"][iva]))),
                        "mae_blend":float(np.mean(np.abs(truth-pb))),
                        "gain_blend_vs_A":float(np.mean(np.abs(truth-baseline[iva])-np.abs(truth-pb)))})
                print(json.dumps({"fold":fold,"B_blend_mae":foldrows[-2]["mae_blend"],
                    "C_blend_mae":foldrows[-1]["mae_blend"],"elapsed_seconds":time.perf_counter()-t0}),flush=True)
            finally:
                val.T.loc[iva,"discount"]=target_series;val.Y=yback
    finally:
        val.features=orig_features;dec.ridge=orig_ridge;s6.ridge_factorized=orig_ridge_factorized

    pB=(preds["B"]["s5"]+preds["B"]["s6"])/2
    pC=(preds["C"]["s5"]+preds["C"]["s6"])/2
    np.savez_compressed(OUT/"p19_oof_predictions.npz",idx=np.arange(5000),fold=folds,
        p12_s5=s5ref,p12_s6=s6ref,p12_A=baseline,p19_B_s5=preds["B"]["s5"],
        p19_B_s6=preds["B"]["s6"],p19_B=pB,p19_C_s5=preds["C"]["s5"],
        p19_C_s6=preds["C"]["s6"],p19_C=pC,delta_oof=delta_oof)

    models={"A_P12":baseline,"B_P12_plus_offset":pB,"C_P12_aux_adjusted":pC}
    sellers=val.T.seller_id.astype(str).to_numpy();unique,codes=np.unique(sellers,return_inverse=True)
    gain={name:np.abs(y-baseline)-np.abs(y-pred) for name,pred in models.items() if name!="A_P12"}
    rng=np.random.default_rng(BOOT_SEED);boot={k:np.empty(5000) for k in gain}
    for i in range(5000):
        w=np.bincount(rng.integers(0,len(unique),len(unique)),minlength=len(unique))[codes]
        for k,g in gain.items():boot[k][i]=np.sum(w*g)/w.sum()
    result={"reference_mae":float(np.abs(y-baseline).mean()),"seed":SEED,"folds":5,
        "elapsed_seconds":time.perf_counter()-t0,"scores":{},"fold_scores":foldrows,
        "auxiliary_overlap_checks":aux_checks,"delta_stability":{},
        "bootstrap_seed":BOOT_SEED,"bootstrap_reps":5000,"bootstrap_cluster":"seller_id",
        "estimate":{"method":"hierarchical median log-price contrast, empirical-Bayes shrinkage",
            "alpha":ALPHA,"min_missing":MIN_MISSING,"min_present":MIN_PRESENT,"levels":LEVELS},
        "reserved_splits_used":[],"test_data_used":False,"external_data":False,
        "pretrained_models":False,"submission_created":False}
    for name,pred in models.items():
        score=float(np.abs(y-pred).mean());r={"mae":score,"gain_vs_A":float(np.abs(y-baseline).mean()-score)}
        if name in boot:r["gain_ci95_seller_bootstrap"]=[float(np.quantile(boot[name],.025)),float(np.quantile(boot[name],.975))]
        result["scores"][name]=r
    df=val.T.copy();missing=df.km.isna().to_numpy();neg=df.price_firm.eq(0).to_numpy();old=df.reg_year.le(2011).to_numpy()
    segments={"old_negotiable_km_missing":neg&old&missing,
        "recent_negotiable_km_missing":neg&~old&missing,"km_observed":~missing,
        "all_km_missing":missing,"negotiable":neg}
    segrows=[]
    for seg,m in segments.items():
        for name,pred in models.items():
            if m.any():segrows.append({"segment":seg,"model":name,"n":int(m.sum()),
                "mae":float(np.abs(y[m]-pred[m]).mean()),
                "gain_vs_A":float(np.abs(y[m]-baseline[m]).mean()-np.abs(y[m]-pred[m]).mean())})
    result["segments"]=segrows
    dmiss=delta_oof[missing]
    result["delta_stability"]={"n_missing":int(missing.sum()),
        "median":float(np.median(dmiss)),"q10":float(np.quantile(dmiss,.1)),
        "q25":float(np.quantile(dmiss,.25)),"q75":float(np.quantile(dmiss,.75)),
        "q90":float(np.quantile(dmiss,.9)),"min":float(np.min(dmiss)),"max":float(np.max(dmiss)),
        "negative_fraction":float(np.mean(dmiss<0)),
        "by_fold":[{"fold":int(f),"n":int(np.sum((folds==f)&missing)),
            "median":float(np.median(delta_oof[(folds==f)&missing]))} for f in range(1,6)]}
    pd.DataFrame(foldrows).to_csv(OUT/"p19_fold_scores.csv",index=False,float_format="%.8f")
    pd.DataFrame(segrows).to_csv(OUT/"p19_segment_scores.csv",index=False,float_format="%.8f")
    pd.DataFrame(aux_checks).to_csv(OUT/"p19_auxiliary_overlap.csv",index=False,float_format="%.8f")
    (OUT/"p19_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=="__main__":main()
