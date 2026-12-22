"""Full five-fold paired OOF metrics and seller-cluster bootstrap for lambda 2."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
N_BOOT=10000
BOOT_SEED=29012026

z=np.load(OUT/"lambda12_oof_predictions.npz")
idx=z["idx"].astype(int);fold=z["fold"].astype(int)
assert len(idx)==5000 and len(np.unique(idx))==5000
assert sorted(np.unique(fold).tolist())==[1,2,3,4,5]
assert all(int((fold==f).sum())==1000 for f in range(1,6))
train=pd.read_csv(ROOT/"data/train.csv").iloc[idx].reset_index(drop=True)
y=train.discount.to_numpy(float)
p1=z["lambda1"].astype(float);p2=z["lambda2"].astype(float)
assert np.isfinite(p1).all() and np.isfinite(p2).all()
loss1=np.abs(y-p1);loss2=np.abs(y-p2);gain=loss1-loss2


def masks_for(d):
    return {
        "all":np.ones(len(d),bool),
        "negotiable":d.price_firm.eq(0).to_numpy(),
        "firm":d.price_firm.eq(1).to_numpy(),
        "negotiable_dealer":(d.price_firm.eq(0)&d.seller_type.eq("dealer")).to_numpy(),
        "negotiable_private":(d.price_firm.eq(0)&d.seller_type.eq("private")).to_numpy(),
        "km_missing":d.km.isna().to_numpy(),
        "negotiable_km_missing":(d.price_firm.eq(0)&d.km.isna()).to_numpy(),
        "km_observed":d.km.notna().to_numpy(),
        "negotiable_km_observed":(d.price_firm.eq(0)&d.km.notna()).to_numpy(),
        "old_le_2011":d.reg_year.le(2011).to_numpy(),
        "recent_gt_2011":d.reg_year.gt(2011).to_numpy(),
    }


def cluster_boot(mask, reps=N_BOOT, seed=BOOT_SEED):
    """Seller-cluster bootstrap, stratified by seller type, for mean paired gain."""
    rng=np.random.default_rng(seed)
    d=train.loc[mask,["seller_id","seller_type"]].copy()
    d["gain"]=gain[mask]
    sums=np.zeros(reps,float);counts=np.zeros(reps,float)
    strata=d.seller_type.dropna().unique().tolist()
    for typ in strata:
        q=d[d.seller_type.eq(typ)]
        grouped=q.groupby("seller_id",sort=False).gain.agg(["sum","size"])
        gs=grouped["sum"].to_numpy(float);gn=grouped["size"].to_numpy(float)
        if len(gs)==0:continue
        for start in range(0,reps,250):
            b=min(250,reps-start)
            draw=rng.integers(0,len(gs),size=(b,len(gs)))
            sums[start:start+b]+=gs[draw].sum(axis=1)
            counts[start:start+b]+=gn[draw].sum(axis=1)
    boot=sums/counts
    return float(np.quantile(boot,.025)),float(np.quantile(boot,.975))


fold_rows=[]
for f in range(1,6):
    m=fold==f
    fold_rows.append({"fold":f,"n":int(m.sum()),"mae_lambda1":float(loss1[m].mean()),
        "mae_lambda2":float(loss2[m].mean()),"gain_lambda2":float(gain[m].mean()),
        "rows_lambda2_better":float(np.mean(gain[m]>0)),"median_paired_gain":float(np.median(gain[m]))})
pd.DataFrame(fold_rows).to_csv(OUT/"full_oof_fold_scores.csv",index=False,float_format="%.8f")

seg_rows=[];boot_rows=[]
for name,mask in masks_for(train).items():
    if not mask.any():continue
    lo,hi=cluster_boot(mask,seed=BOOT_SEED+len(boot_rows))
    boot_rows.append({"segment":name,"n":int(mask.sum()),"sellers":int(train.loc[mask,"seller_id"].nunique()),
        "mean_paired_gain":float(gain[mask].mean()),"ci95_low":lo,"ci95_high":hi,
        "share_rows_candidate_better":float(np.mean(gain[mask]>0))})
    for f in range(1,6):
        m=mask&(fold==f)
        if not m.any():continue
        seg_rows.append({"segment":name,"fold":f,"n":int(m.sum()),
            "mae_lambda1":float(loss1[m].mean()),"mae_lambda2":float(loss2[m].mean()),
            "gain_lambda2":float(gain[m].mean()),"share_candidate_better":float(np.mean(gain[m]>0)),
            "coverage_strict_below_lambda1":float(np.mean(y[m]<p1[m])),
            "coverage_below_equal_lambda1":float(np.mean(y[m]<=p1[m])),
            "coverage_strict_below_lambda2":float(np.mean(y[m]<p2[m])),
            "coverage_below_equal_lambda2":float(np.mean(y[m]<=p2[m])),
            "median_error_lambda1":float(np.median(y[m]-p1[m])),
            "median_error_lambda2":float(np.median(y[m]-p2[m]))})
pd.DataFrame(seg_rows).to_csv(OUT/"full_oof_segment_by_fold.csv",index=False,float_format="%.8f")
pd.DataFrame(boot_rows).to_csv(OUT/"paired_gain_seller_bootstrap.csv",index=False,float_format="%.8f")

global_lo,global_hi=cluster_boot(np.ones(len(train),bool))
summary={"rows":len(train),"folds":5,"seed":947123,"mae_lambda1":float(loss1.mean()),
    "mae_lambda2":float(loss2.mean()),"mean_paired_gain_lambda2":float(gain.mean()),
    "seller_cluster_bootstrap_95ci":[global_lo,global_hi],
    "share_rows_lambda2_lower_loss":float(np.mean(gain>0)),
    "median_paired_gain":float(np.median(gain)),
    "folds_with_positive_gain":int(sum(r["gain_lambda2"]>0 for r in fold_rows)),
    "reserved_splits_used":[],"lambda_not_retuned":True,"external_data":False,
    "reference_submission_modified":False}
(OUT/"full_oof_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print("GLOBAL OOF",json.dumps(summary,indent=2))
print("FOLD SCORES")
print(pd.DataFrame(fold_rows).to_string(index=False))
print("SEGMENT SELLER-CLUSTER BOOTSTRAP")
print(pd.DataFrame(boot_rows).to_string(index=False))
print("IMPORTANT SEGMENTS BY FOLD")
print(pd.DataFrame(seg_rows).query("segment in ['negotiable_km_missing','negotiable_dealer','negotiable_private']").to_string(index=False))
