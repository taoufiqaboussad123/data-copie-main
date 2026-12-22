"""OOF error complementarity and cross-fold-only ensemble weight evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
z=np.load(OUT/"prototype_oof_predictions.npz")
idx=z["idx"].astype(int);fold=z["fold"].astype(int)
t=pd.read_csv(Path(__file__).resolve().parents[2]/"data/train.csv")
y=t.discount.to_numpy(float)[idx]
names=["decote_net","qrf","economic_log_ratio"]
p={k:z[k].astype(float) for k in names}
errors={k:y-p[k] for k in names}
corr=[]
for i,a in enumerate(names):
    for b in names[i+1:]:
        corr.append({"model_a":a,"model_b":b,
            "signed_error_correlation":float(np.corrcoef(errors[a],errors[b])[0,1]),
            "absolute_error_correlation":float(np.corrcoef(np.abs(errors[a]),np.abs(errors[b]))[0,1]),
            "same_direction_error_share":float(np.mean(np.sign(errors[a])==np.sign(errors[b])))})
pd.DataFrame(corr).to_csv(OUT/"error_complementarity.csv",index=False,float_format="%.8f")

# Coarse simplex search is done on one fold, then evaluated exclusively on the other.
grid=[]
for i in range(11):
    for j in range(11-i):
        k=10-i-j
        grid.append(np.array([i,j,k],float)/10)
ensemble=[]
for eval_fold in (1,2):
    tune_fold=3-eval_fold
    itune=fold==tune_fold;ieval=fold==eval_fold
    best_score=np.inf;best_w=None
    for w in grid:
        pred=sum(wi*p[name][itune] for wi,name in zip(w,names))
        score=float(np.mean(np.abs(y[itune]-pred)))
        # Deterministic tie-break: fewer active models, then more weight on reference.
        key=(score,int(np.count_nonzero(w)),float(-w[0]))
        if best_w is None or key<best_key:
            best_score=score;best_w=w;best_key=key
    eval_pred=sum(wi*p[name][ieval] for wi,name in zip(best_w,names))
    ensemble.append({"tuning_fold":tune_fold,"evaluation_fold":eval_fold,
        "weight_decote_net":float(best_w[0]),"weight_qrf":float(best_w[1]),
        "weight_economic_ratio":float(best_w[2]),
        "tuning_mae":best_score,"evaluation_mae":float(np.mean(np.abs(y[ieval]-eval_pred))),
        "evaluation_baseline_mae":float(np.mean(np.abs(y[ieval]-p["decote_net"][ieval]))),
        "evaluation_gain":float(np.mean(np.abs(y[ieval]-p["decote_net"][ieval]))-
                                np.mean(np.abs(y[ieval]-eval_pred)))})
pd.DataFrame(ensemble).to_csv(OUT/"crossfit_ensemble.csv",index=False,float_format="%.8f")

fold_scores=[]
for f in (1,2):
    m=fold==f
    for name in names:
        fold_scores.append({"fold":f,"model":name,"mae":float(np.mean(np.abs(y[m]-p[name][m]))),
                           "bias_diagnostic_only":float(np.mean(errors[name][m]))})
summary={"fold_scores":fold_scores,"error_complementarity":corr,
    "crossfit_ensemble":ensemble,
    "mean_crossfit_ensemble_mae":float(np.average([r["evaluation_mae"] for r in ensemble],weights=[np.sum(fold==r["evaluation_fold"]) for r in ensemble])),
    "mean_reference_mae":float(np.mean(np.abs(errors["decote_net"]))),
    "reserved_splits_used":[],"weight_selection_disjoint_from_evaluation":True}
(OUT/"complementarity_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print("OOF error correlations")
print(pd.DataFrame(corr).to_string(index=False))
print("Cross-fold weight selection and evaluation")
print(pd.DataFrame(ensemble).to_string(index=False))
print("Mean cross-fitted ensemble MAE",summary["mean_crossfit_ensemble_mae"])
