"""P11 two-fold test: target-free Bayesian mileage posterior features."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from research.campagne_01 import validation as val,decote as dec
from research.campagne_01.distribution import inner_splits
from kit.research_missingness_local_20261213 import HGB_PARAMS,RESIDUAL_PARAMS

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SEED=947123
NAME="p9_lambda"
POSTERIOR_SCALE=1.0
SENSITIVITY=(0.75,1.0,1.5)
QUANTILES=np.linspace(.05,.95,11)
P11_COLS=["p11_km_mean","p11_logkm_mean","p11_logkm_sd","p11_km_q10","p11_km_q90",
          "p11_entropy","p11_market_price_mean","p11_market_price_sd","p11_log_price_gap"]


def posterior_design(df,km_log=None,for_price=False):
    d=dec.normalized(df,"deux")
    rows=[]
    for i,x in enumerate(d.itertuples()):
        r={}
        for c in ("make","model","fuel","body_type","gearbox","origin","first_owner","service_history",
                  "seller_type","price_firm"):
            r[c+"="+str(getattr(x,c))]=1.
        r["make_model="+str(x.make)+"|"+str(x.model)]=1.
        r["year"]=float(x.reg_year)
        r["age"]=max(0.,2026-float(x.reg_year))
        r["engine_log"]=float(np.log(max(float(x.engine_l),.01)))
        r["fiscal_power"]=float(x.fiscal_power)
        r["age2"]=(r["age"]/10.)**2
        r["engine_age"]=r["engine_log"]*r["age"]/10.
        if for_price:
            lm=float(km_log[i]) if km_log is not None else (float(np.log1p(x.km)) if pd.notna(x.km) else 0.)
            r["logkm"]=lm
            r["logkm2"]=lm*lm
            r["km_year"]=lm*(r["year"]-2010.)/10.
            r["km_engine"]=lm*r["engine_log"]
        rows.append(r)
    return rows


def weighted_stats(weights,grid_log,price_log):
    w=np.asarray(weights,float); w=np.maximum(w,1e-12); w=w/w.sum()
    km=np.expm1(grid_log)
    mean_km=float(w@km); mean_log=float(w@grid_log)
    sd_log=float(np.sqrt(max(0.,w@((grid_log-mean_log)**2))))
    c=np.cumsum(w)
    q10=float(km[min(np.searchsorted(c,.1),len(km)-1)])
    q90=float(km[min(np.searchsorted(c,.9),len(km)-1)])
    ent=float(-np.sum(w*np.log(w))/max(np.log(len(w)),1e-9)) if len(w)>1 else 0.
    vals=np.exp(np.clip(price_log,-20,30))
    pmean=float(w@vals); psd=float(np.sqrt(max(0.,w@((vals-pmean)**2))))
    return np.array([mean_km,mean_log,sd_log,q10,q90,ent,pmean,psd],float)


def posterior_model(train,query,seed,grp=False,scales=SENSITIVITY):
    """Fit conditional mileage prior and asking-price likelihood on train only."""
    tr=dec.normalized(train,"deux"); q=dec.normalized(query,"deux")
    mask=tr.km.notna().to_numpy() & np.isfinite(tr.km.to_numpy(float))
    known=tr.iloc[np.flatnonzero(mask)].copy()
    if len(known)<100: raise ValueError("Too few known mileages for P11 models")
    logkm=np.log1p(known.km.to_numpy(float))
    grid=np.unique(np.quantile(logkm,QUANTILES))
    if len(grid)<3: grid=np.unique(np.quantile(logkm,np.linspace(0,1,11)))
    bounds=(grid[:-1]+grid[1:])/2
    ybin=np.digitize(logkm,bounds)
    prior_rows=posterior_design(known,for_price=False)
    enc0=DictVectorizer(sparse=False)
    X0=enc0.fit_transform(prior_rows)
    clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.05,
        min_samples_leaf=25,l2_regularization=5.,random_state=seed)
    clf.fit(X0,ybin)
    missing=np.flatnonzero(q.km.isna().to_numpy())
    out={"prior":np.zeros((len(query),len(P11_COLS))),"posterior":{},"sensitivity":{},
         "grid_logkm":grid,"missing_positions":missing,"prior_prob":None,"scenario_price_log":None,
         "sigma_by_seller":{},"bias_by_seller":{}}
    if not len(missing): return out
    miss=q.iloc[missing]
    qm_rows=posterior_design(miss,for_price=False)
    rawprobs=clf.predict_proba(enc0.transform(qm_rows))
    prior=np.zeros((len(missing),len(grid)))
    for j,c in enumerate(clf.classes_): prior[:,int(c)]=rawprobs[:,j]
    prior=np.maximum(prior,1e-10); prior/=prior.sum(axis=1,keepdims=True)

    # Asking price is modeled only from known-km records. OOF residuals capture
    # both price-model noise and unobserved seller markup for the likelihood width.
    price_rows=posterior_design(known,for_price=True)
    yprice=np.log(np.maximum(known.price_mad.to_numpy(float),1.))
    oof=np.full(len(known),np.nan)
    for j,(ia,ib) in enumerate(inner_splits(known,seed+193,grp,3)):
        en=DictVectorizer(sparse=False)
        xx=en.fit_transform([price_rows[k] for k in ia])
        xv=en.transform([price_rows[k] for k in ib])
        pm=HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=15,learning_rate=.05,
            min_samples_leaf=25,l2_regularization=8.,loss="squared_error",random_state=seed+j+51)
        pm.fit(xx,yprice[ia]); oof[ib]=pm.predict(xv)
    assert np.isfinite(oof).all()
    resid=yprice-oof
    global_med=float(np.median(resid)); global_sigma=max(.06,float(1.4826*np.median(np.abs(resid-global_med))))
    seller=known.seller_type.astype(str).to_numpy()
    for typ in np.unique(seller):
        rr=resid[seller==typ]
        if len(rr)>=50:
            med=float(np.median(rr)); sig=max(.06,float(1.4826*np.median(np.abs(rr-med))))
        else: med,sig=global_med,global_sigma
        out["bias_by_seller"][typ]=float(np.clip(med,-.2,.2))
        out["sigma_by_seller"][typ]=float(sig)
    en=DictVectorizer(sparse=False)
    Xp=en.fit_transform(price_rows)
    pm=HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=15,learning_rate=.05,
        min_samples_leaf=25,l2_regularization=8.,loss="squared_error",random_state=seed+851)
    pm.fit(Xp,yprice)
    nmiss=len(miss); ngrid=len(grid)
    expanded=pd.concat([miss]*ngrid,ignore_index=True)
    expanded_rows=posterior_design(expanded,km_log=np.repeat(grid,nmiss),for_price=True)
    scen_price=pm.predict(en.transform(expanded_rows)).reshape(ngrid,nmiss).T
    # Adjust expected displayed price by the cross-fitted seller-type residual center.
    typ=miss.seller_type.astype(str).to_numpy()
    bias=np.array([out["bias_by_seller"].get(t,global_med) for t in typ])
    sigma=np.array([out["sigma_by_seller"].get(t,global_sigma) for t in typ])
    scen_price=scen_price+bias[:,None]
    observed=np.log(np.maximum(miss.price_mad.to_numpy(float),1.))
    for r,pos in enumerate(missing):
        prior_stats=weighted_stats(prior[r],grid,scen_price[r])
        out["prior"][pos,:8]=prior_stats
        for scale in scales:
            s=max(.04,sigma[r]*float(scale))
            z=(observed[r]-scen_price[r])/s
            logw=np.log(prior[r])-.5*z*z-np.log(s)
            logw-=np.max(logw); post=np.exp(logw); post/=post.sum()
            stats=weighted_stats(post,grid,scen_price[r])
            out["sensitivity"].setdefault(float(scale),np.zeros_like(out["prior"]))[pos,:8]=stats
            if float(scale)==POSTERIOR_SCALE:
                out["posterior"][pos]=post
                out["sensitivity"][float(scale)][pos,8]=observed[r]-np.log(max(stats[6],1.))
        out["prior"][pos,8]=observed[r]-np.log(max(prior_stats[6],1.))
    out["prior_prob"]=prior; out["scenario_price_log"]=scen_price
    return out


def attach_variant(base_tr,base_va,post,ntrain,variant):
    f=post["prior"] if variant=="prior" else post["sensitivity"][POSTERIOR_SCALE]
    ft=pd.DataFrame(f[:ntrain],index=base_tr.index,columns=P11_COLS)
    fv=pd.DataFrame(f[ntrain:],index=base_va.index,columns=P11_COLS)
    return pd.concat([base_tr,ft],axis=1),pd.concat([base_va,fv],axis=1)


def run_candidates(tr,va,fold,seed,grp=False):
    rs=seed+100*fold
    x,b=val.features(tr,va,"deux",rs,grp,False)
    post=posterior_model(tr,pd.concat([tr,va],axis=0),rs+17,grp)
    matrices={}
    for variant in ("prior","posterior"):
        xv,bv=attach_variant(x,b,post,len(tr),variant)
        matrices[variant]=val.prep_dense(xv,bv)
    ix=np.flatnonzero(tr.price_firm.to_numpy()==0)
    outer={}
    for variant,(a,bb) in matrices.items():
        model=val.HGB(**dict(HGB_PARAMS,random_state=seed+fold)).fit(a[ix],tr.discount.to_numpy(float)[ix])
        outer[variant]=np.maximum(0,model.predict(bb)); outer[variant][va.price_firm.to_numpy()==1]=0.
    parts={"prior":[],"posterior":[]}
    for j,(ia,ib) in enumerate(inner_splits(tr.iloc[ix],seed+707+fold,grp,3)):
        tri=tr.iloc[ix[ia]]; hoi=tr.iloc[ix[ib]]
        rs2=seed+10000*fold+j
        xf,xv=val.features(tri,hoi,"deux",rs2,grp,True)
        post_inner=posterior_model(tri,pd.concat([tri,hoi],axis=0),rs2+17,grp)
        for variant in ("prior","posterior"):
            xfi,xvi=attach_variant(xf,xv,post_inner,len(tri),variant)
            ai,bi=val.prep_dense(xfi,xvi)
            mi=val.HGB(**dict(HGB_PARAMS,random_state=seed+fold*1000+j)).fit(ai,tri.discount.to_numpy(float))
            pi=np.maximum(0,mi.predict(bi))
            q=xvi[val.cols].copy(); q["base_oof_prediction"]=pi; q.index=ix[ib]
            parts[variant].append(q)
    predictions={}
    for variant in ("prior","posterior"):
        meta=pd.concat(parts[variant]).sort_index(); assert np.array_equal(meta.index.to_numpy(),ix)
        predictions[variant]=val.correction(meta,b,tr.discount.to_numpy(float)[ix],
                                             outer[variant],seed+fold)
    return predictions,post


def mask_eval(train,seed,grp=False):
    known=train.loc[train.km.notna()].copy()
    gss=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+491)
    ia,ib=next(gss.split(known,groups=known.seller_id.astype(str)))
    fit=known.iloc[ia].copy(); hidden=known.iloc[ib].copy()
    truth=hidden.km.to_numpy(float); hidden["km"]=np.nan
    post=posterior_model(fit,hidden,seed+771,grp)
    loggrid=post["grid_logkm"]
    records=[]
    for variant in ["prior"]+[str(s) for s in SENSITIVITY]:
        pred=post["prior"] if variant=="prior" else post["sensitivity"][float(variant)]
        kmmean=pred[:,0]; q10=pred[:,3]; q90=pred[:,4]
        # Posterior median on discrete grid is reconstructed from stored weights when available.
        if variant=="prior": weights=post["prior_prob"]
        else:
            scale=float(variant); scen=post["scenario_price_log"]
            s=np.array([post["sigma_by_seller"].get(str(t),.3)*scale for t in hidden.seller_type.astype(str)])
            bias=np.array([post["bias_by_seller"].get(str(t),0.) for t in hidden.seller_type.astype(str)])
            logp=np.log(np.maximum(hidden.price_mad.to_numpy(float),1.))
            # Re-evaluate the stored prior with identical likelihood assumptions.
            z=(logp[:,None]-scen)/np.maximum(s[:,None],.04)
            lw=np.log(np.maximum(post["prior_prob"],1e-12))-.5*z*z-np.log(np.maximum(s[:,None],.04))
            lw-=lw.max(axis=1,keepdims=True); weights=np.exp(lw); weights/=weights.sum(axis=1,keepdims=True)
        med=np.array([np.expm1(loggrid[min(np.searchsorted(np.cumsum(w),.5),len(w)-1)]) for w in weights])
        ltruth=np.log1p(truth); lpred=np.log1p(np.maximum(med,0))
        within=(truth>=q10)&(truth<=q90)
        # Discrete log score is evaluated on the grid bin nearest to the hidden mileage.
        binid=np.argmin(np.abs(loggrid[None,:]-ltruth[:,None]),axis=1)
        logscore=float(np.mean(-np.log(np.maximum(weights[np.arange(len(truth)),binid],1e-10))))
        records.append({"variant":variant,"n":len(truth),"mae_logkm":float(np.mean(np.abs(ltruth-lpred))),
            "median_abs_km_error":float(np.median(np.abs(truth-med))),
            "median_relative_abs_error":float(np.median(np.abs(truth-med)/np.maximum(truth,1000))),
            "coverage_q10_q90":float(np.mean(within)),"mean_interval_width_km":float(np.mean(q90-q10)),
            "discrete_log_score":logscore})
    return records


def metric(truth,pred): return float(np.mean(np.abs(truth-pred)))


def main():
    val.protocols[NAME]=(SEED,False)
    parity=json.loads((ROOT/"research/campagne_p10/baseline_parity_p9.json").read_text())
    assert parity["all_parity_checks_passed"]
    with np.load(ROOT/"research/campagne_p9/lambda12_oof_predictions.npz") as z:
        ref={int(i):(int(f),float(p)) for i,f,p in zip(z["idx"],z["fold"],z["lambda1"])}
    all_predictions={"prior":[],"posterior":[]}; ids=[]; folds=[]; reconstruction=[]; missing_summary=[]; times=[]
    start_all=time.perf_counter()
    for fold,(itr,iva) in enumerate(val.partitions(NAME)[:2],1):
        original=val.T.loc[iva,"discount"].copy(); yback=val.Y.copy()
        val.Y=dec.Y=yback.copy(); val.T.loc[iva,"discount"]=np.nan; val.Y[iva]=np.nan
        try:
            tr,va=val.T.iloc[itr],val.T.iloc[iva]; truth=original.to_numpy(float)
            # Artificial masking evaluates inference without looking at hidden mileage.
            reconstruction.extend([{"fold":fold,**r} for r in mask_eval(tr,SEED+fold,False)])
            t0=time.perf_counter()
            fold_preds,posterior=run_candidates(tr,va,fold,SEED,False)
            # Summaries for genuinely missing mileage use the same fold-fitted posterior.
            nmiss=int(va.km.isna().sum())
            if nmiss:
                miss_mask=va.km.isna().to_numpy()
                pp=posterior["sensitivity"][POSTERIOR_SCALE][len(tr):][miss_mask]
                missing_summary.append({"fold":fold,"n_true_missing":nmiss,
                    "mean_prior_km":float(np.mean(posterior["prior"][len(tr):][miss_mask,0])),
                    "mean_posterior_km":float(np.mean(pp[:,0])),
                    "mean_posterior_logkm_sd":float(np.mean(pp[:,2])),
                    "mean_normalized_entropy":float(np.mean(pp[:,5])),
                    "mean_integrated_market_price":float(np.mean(pp[:,6])),
                    "mean_integrated_price_sd":float(np.mean(pp[:,7]))})
            else: missing_summary.append({"fold":fold,"n_true_missing":0})
            for variant in ("prior","posterior"):
                all_predictions[variant].append(fold_preds[variant])
            p0=np.array([ref[int(i)][1] for i in iva])
            assert all(ref[int(i)][0]==fold for i in iva)
            for name,p in [("rank0_reference",p0),("prior",fold_preds["prior"]),("posterior",fold_preds["posterior"] )]:
                print({"fold":fold,"model":name,"mae":metric(truth,p)},flush=True)
            ids.append(iva); folds.append(np.full(len(iva),fold)); times.append(time.perf_counter()-t0)
            print({"fold":fold,"gain_prior":metric(truth,p0)-metric(truth,fold_preds["prior"]),
                "gain_posterior":metric(truth,p0)-metric(truth,fold_preds["posterior"]),
                "elapsed_sec":times[-1],"elapsed_total_sec":time.perf_counter()-start_all},flush=True)
        finally:
            val.T.loc[iva,"discount"]=original; val.Y=dec.Y=yback
    idx=np.concatenate(ids); fids=np.concatenate(folds); y=val.Y[idx]
    p0=np.array([ref[int(i)][1] for i in idx]); pp={k:np.concatenate(v) for k,v in all_predictions.items()}
    np.savez_compressed(OUT/"p11_twofold_oof_predictions.npz",idx=idx,fold=fids,rank0=p0,prior=pp["prior"],posterior=pp["posterior"])
    pd.DataFrame(reconstruction).to_csv(OUT/"p11_masked_km_reconstruction.csv",index=False,float_format="%.8f")
    pd.DataFrame(missing_summary).to_csv(OUT/"p11_true_missing_summaries.csv",index=False,float_format="%.8f")
    fold_scores=[]
    for fold in (1,2):
        m=fids==fold
        fold_scores.append({"fold":fold,"n":int(m.sum()),"rank0_mae":metric(y[m],p0[m]),
            "prior_mae":metric(y[m],pp["prior"][m]),"posterior_mae":metric(y[m],pp["posterior"][m]),
            "gain_prior":metric(y[m],p0[m])-metric(y[m],pp["prior"][m]),
            "gain_posterior":metric(y[m],p0[m])-metric(y[m],pp["posterior"][m])})
    summary={"experiment":"Bayesian mileage posterior from vehicle covariates and asking price",
        "fold_scores":fold_scores,"global_mae":{"rank0":metric(y,p0),"prior_only":metric(y,pp["prior"]),
            "conditioned_on_price":metric(y,pp["posterior"])},
        "gain_over_rank0":{"prior_only":metric(y,p0)-metric(y,pp["prior"]),
            "conditioned_on_price":metric(y,p0)-metric(y,pp["posterior"])},
        "mask_reconstruction":reconstruction,"true_missing_summaries":missing_summary,
        "posterior":{"quantiles":QUANTILES.tolist(),"margin_scale":POSTERIOR_SCALE,
            "sensitivity_scales":list(SENSITIVITY),"seller_margin":"cross-fitted log-price residual center and robust dispersion by seller type"},
        "development_seed":SEED,"folds":[1,2],"reserved_splits_used":[],"official_data_only":True,
        "discount_used_in_mileage_inference":False,"submission5_modified":False,
        "elapsed_seconds":time.perf_counter()-start_all}
    (OUT/"p11_twofold_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("SUMMARY",json.dumps(summary,indent=2),flush=True)

if __name__=="__main__": main()
