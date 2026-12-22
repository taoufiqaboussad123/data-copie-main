"""Summarize saved P10 OOF predictions without fitting any model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from research.campagne_01.validation import T
from research.campagne_01 import validation as val, decote as dec
from research.campagne_p10.run_rank2_screen import keys_years, bucket_counts
val.protocols["p9_lambda"]=(947123,False)

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
with np.load(OUT/"rank2_full_oof_predictions.npz") as z:
    idx=z["idx"].astype(int); folds=z["fold"].astype(int)
    p2=z["rank2"].astype(float); aux2=z["log_net_rank2"].astype(float); aux0=z["log_net_rank0"].astype(float)
with np.load(ROOT/"research/campagne_p9/lambda12_oof_predictions.npz") as z:
    ref={int(i):(int(f),float(p)) for i,f,p in zip(z["idx"],z["fold"],z["lambda1"])}
p0=np.array([ref[int(i)][1] for i in idx])
assert all(ref[int(i)][0]==int(f) for i,f in zip(idx,folds))
y=T.iloc[idx].discount.to_numpy(float)
price=np.log(T.iloc[idx].price_mad.where(T.iloc[idx].price_mad>=1000,T.iloc[idx].price_mad*1000).to_numpy(float))
ztrue=price+np.log1p(-y/100.)
fold_scores=[]
for f in range(1,6):
    m=folds==f
    fold_scores.append({"fold":f,"n":int(m.sum()),"mae_rank0":float(np.mean(np.abs(y[m]-p0[m]))),
        "mae_rank2":float(np.mean(np.abs(y[m]-p2[m]))),
        "gain_rank2":float(np.mean(np.abs(y[m]-p0[m]))-np.mean(np.abs(y[m]-p2[m])))})
segments=pd.read_csv(OUT/"rank2_full_segments.csv")
a=segments[segments.model=="rank0_reference"].set_index(["fold","segment"])
b=segments[segments.model=="rank2"].set_index(["fold","segment"])
q=a.join(b,lsuffix="_0",rsuffix="_2")
q["gain"]=q.mae_discount_0-q.mae_discount_2
segment_summary=[]
for s,g in q.groupby(level="segment",sort=False):
    n=int(g.n_0.sum())
    segment_summary.append({"segment":s,"n_fold_rows":n,
        "mae_rank0":float(np.average(g.mae_discount_0,weights=g.n_0)),
        "mae_rank2":float(np.average(g.mae_discount_2,weights=g.n_2)),
        "gain":float(np.average(g.gain,weights=g.n_0)),
        "folds_positive":int((g.gain>0).sum()),"folds":int(len(g))})
sellers=T.iloc[idx].seller_id.astype(str).to_numpy()
unique=np.unique(sellers); groups={s:np.flatnonzero(sellers==s) for s in unique}
rng=np.random.default_rng(947123); draws=[]
loss0=np.abs(y-p0); loss2=np.abs(y-p2)
for _ in range(5000):
    sample=rng.choice(unique,size=len(unique),replace=True)
    ix=np.concatenate([groups[s] for s in sample])
    draws.append(float(np.mean(loss0[ix]-loss2[ix])))
subgroup_names=["negotiable_dealer","negotiable_private","km_missing","km_observed",
    "cell_absent","cell_rare_1_4","cell_frequent_5plus"]
subgroup_masks={s:np.zeros(len(idx),bool) for s in subgroup_names}
fallback_rows=[]
pos=0
for f,(itr,iva) in enumerate(val.partitions("p9_lambda"),1):
    n=len(iva); sl=slice(pos,pos+n); va=T.iloc[iva]; tr=T.iloc[itr]
    subgroup_masks["negotiable_dealer"][sl]=(va.price_firm.eq(0)&va.seller_type.eq("dealer")).to_numpy()
    subgroup_masks["negotiable_private"][sl]=(va.price_firm.eq(0)&va.seller_type.eq("private")).to_numpy()
    subgroup_masks["km_missing"][sl]=va.km.isna().to_numpy()
    subgroup_masks["km_observed"][sl]=va.km.notna().to_numpy()
    bucket,_=bucket_counts(tr,va)
    for label in ("absent","rare_1_4","frequent_5plus"):
        subgroup_masks["cell_"+label][sl]=(bucket==label)
    tm,ty=keys_years(tr); vm,vy=keys_years(va)
    train_models=set(tm); train_years=set(ty[np.isfinite(ty)])
    fallback_rows.append({"fold":f,"n":n,"unknown_model_key":int(sum(m not in train_models for m in vm)),
        "unknown_year":int(sum(not np.isfinite(y) or y not in train_years for y in vy)),
        "model_known_year_known_but_cell_absent":int(np.sum(np.array([m in train_models for m in vm]) &
             np.array([y in train_years for y in vy]) & (bucket=="absent")))})
    pos+=n
subgroup_bootstrap=[]
for name,mask in subgroup_masks.items():
    if not mask.any(): continue
    vals=[]
    for _ in range(2500):
        sample=rng.choice(unique,size=len(unique),replace=True)
        ix=np.concatenate([groups[s] for s in sample])
        ix=ix[mask[ix]]
        if len(ix): vals.append(float(np.mean(loss0[ix]-loss2[ix])))
    subgroup_bootstrap.append({"segment":name,"n":int(mask.sum()),
        "gain":float(np.mean((loss0-loss2)[mask])),
        "seller_bootstrap_95pct_ci":[float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]})
summary={"experiment":"P10 rank 2 versus frozen P9 lambda=1 / decote_net",
    "development_seed":947123,"folds":fold_scores,
    "mae_rank0":float(loss0.mean()),"mae_rank2":float(loss2.mean()),
    "gain_rank2":float((loss0-loss2).mean()),"paired_seller_bootstrap_95pct_ci":
        [float(np.quantile(draws,.025)),float(np.quantile(draws,.975))],
    "fraction_rows_improved":float(np.mean(loss2<loss0)),
    "auxiliary_log_net":{"rank0_mae":float(np.mean(np.abs(ztrue-aux0))),
        "rank2_mae":float(np.mean(np.abs(ztrue-aux2))),
        "rank0_rmse":float(np.sqrt(np.mean((ztrue-aux0)**2))),
        "rank2_rmse":float(np.sqrt(np.mean((ztrue-aux2)**2))),
        "rank0_correlation":float(np.corrcoef(ztrue,aux0)[0,1]),
        "rank2_correlation":float(np.corrcoef(ztrue,aux2)[0,1]),
        "mean_absolute_improvement":float(np.mean(np.abs(ztrue-aux0))-np.mean(np.abs(ztrue-aux2))),
        "caveat":"Quality of observed log net price prediction only; not evidence of intrinsic value recovery"},
    "segments":segment_summary,"seller_clusters":int(len(unique),),
    "subgroup_seller_bootstrap":subgroup_bootstrap,"fallback_usage":fallback_rows,
    "reserved_splits_used":[],"official_data_only":True,"fifth_submission_untouched":True}
(OUT/"rank2_full_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2))
