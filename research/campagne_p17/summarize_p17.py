"""Recompute P17 metrics/paired bootstrap from frozen OOF predictions only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
train = pd.read_csv(ROOT/"data/train.csv")
with np.load(OUT/"p17_oof_predictions.npz") as z:
    fold = z["fold"].astype(int)
    ref = z["reference_p12_blend"].astype(float)
    p5 = z["p17_s5_no_history"].astype(float)
    p6 = z["p17_s6_no_history"].astype(float)
    pblend = z["p17_blend_50_50"].astype(float)
y = train.discount.to_numpy(float)
assert np.isfinite(np.column_stack([ref,p5,p6,pblend])).all()
assert abs(np.mean(np.abs(y-ref))-3.1590342974982013)<1e-10

models={"P12 reference 50/50":ref,"P17 S5 auxiliary sans entretien":p5,
        "P17 S6 auxiliary sans entretien":p6,"P17 blend 50/50":pblend}
names=[n for n in models if n!="P12 reference 50/50"]
gains={n:np.abs(y-ref)-np.abs(y-models[n]) for n in names}
seller=train.seller_id.astype(str).to_numpy()
_,codes=np.unique(seller,return_inverse=True)
rng=np.random.default_rng(17017)
boot={n:np.empty(5000) for n in names}
for b in range(5000):
    counts=np.bincount(rng.integers(0,codes.max()+1,codes.max()+1),minlength=codes.max()+1)
    w=counts[codes]
    for n in names: boot[n][b]=np.sum(w*gains[n])/w.sum()

summary={"experiment":"P17 service_history excluded only from S5/S6 auxiliary valuation designs",
 "baseline_mae":float(np.abs(y-ref).mean()),"seed":947123,"folds":5,
 "bootstrap_seed":17017,"bootstrap_reps":5000,"bootstrap_cluster":"seller_id",
 "scores":{},"fold_scores":[],"segments":[],"history_residual_contrast":{},
 "reserved_splits_used":[],"test_data_used":False,"external_data":False,
 "pretrained_models":False,"submission_created":False,
 "note":"CIs use paired MAE loss differences (reference absolute error minus candidate absolute error)."}
for name,pred in models.items():
    mae=float(np.abs(y-pred).mean())
    rec={"mae":mae,"gain_vs_p12":float(np.abs(y-ref).mean()-mae)}
    if name in boot:
        rec["gain_ci95_seller_bootstrap"]=[float(np.quantile(boot[name],.025)),float(np.quantile(boot[name],.975))]
    summary["scores"][name]=rec
    for f in range(1,6):
        m=fold==f
        summary["fold_scores"].append({"fold":f,"model":name,"n":int(m.sum()),
            "mae":float(np.abs(y[m]-pred[m]).mean()),
            "gain_vs_p12":float(np.abs(y[m]-ref[m]).mean()-np.abs(y[m]-pred[m]).mean())})

hist=train.service_history.fillna("absent").astype(str)
masksets={"all":np.ones(len(train),bool),"seller_dealer":train.seller_type.eq("dealer").to_numpy(),
 "seller_private":train.seller_type.eq("private").to_numpy(),
 "firm":train.price_firm.eq(1).to_numpy(),"negotiable":train.price_firm.eq(0).to_numpy(),
 "km_missing":train.km.isna().to_numpy(),"km_observed":train.km.notna().to_numpy(),
 "old_le_2011":train.reg_year.le(2011).to_numpy(),"recent_gt_2011":train.reg_year.gt(2011).to_numpy(),
 "neg_dealer":(train.price_firm.eq(0)&train.seller_type.eq("dealer")).to_numpy(),
 "neg_private":(train.price_firm.eq(0)&train.seller_type.eq("private")).to_numpy(),
 "neg_km_missing":(train.price_firm.eq(0)&train.km.isna()).to_numpy(),
 "neg_old_no_km":(train.price_firm.eq(0)&train.reg_year.le(2011)&train.km.isna()).to_numpy()}
for value in hist.unique(): masksets["history_"+value]=hist.eq(value).to_numpy()
for seg,m in masksets.items():
    for name,pred in models.items():
        if m.any():
            summary["segments"].append({"segment":seg,"model":name,"n":int(m.sum()),
              "sellers":int(train.loc[m,"seller_id"].nunique()),
              "mae":float(np.abs(y[m]-pred[m]).mean()),
              "gain_vs_p12":float(np.abs(y[m]-ref[m]).mean()-np.abs(y[m]-pred[m]).mean())})
for name,pred in [("P12",ref),("P17 blend",pblend)]:
    residual=y-pred
    by={v:float(np.median(residual[hist.to_numpy()==v])) for v in hist.unique()}
    summary["history_residual_contrast"][name]={"median_residual_by_history":by,
       "non_minus_oui":by.get("non",np.nan)-by.get("oui",np.nan)}

pd.DataFrame(summary["fold_scores"]).to_csv(OUT/"p17_fold_scores.csv",index=False,float_format="%.8f")
pd.DataFrame(summary["segments"]).to_csv(OUT/"p17_segment_scores.csv",index=False,float_format="%.8f")
(OUT/"p17_summary_corrected.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
print(json.dumps(summary["scores"],indent=2))
print("history residual contrasts",summary["history_residual_contrast"])
