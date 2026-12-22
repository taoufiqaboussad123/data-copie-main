"""Paired P20-D analysis from saved OOF predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from kit.data import DATA
from research.campagne_p20.run_p20a import make_masks

OUT=Path(__file__).resolve().parent
NAMES=("S5","new","blend","P12")
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def main():
    d=pd.read_csv(DATA/"train.csv");y=d.discount.to_numpy(float)
    with np.load(OUT/"p20d_oof.npz",allow_pickle=False) as z:
        assert np.array_equal(z["idx"],np.arange(len(d)))
        fold=z["fold"].copy();p={k:z[k].copy() for k in NAMES}
    assert all(np.isfinite(v).all() for v in p.values())
    assert np.allclose(p["blend"],(p["S5"]+p["new"])/2,rtol=0,atol=1e-12)
    losses={k:abs(y-v) for k,v in p.items()}
    contrasts=[(c,r) for r in ("S5","P12") for c in ("new","blend")]
    gains=np.column_stack([losses[r]-losses[c] for c,r in contrasts])
    codes,groups=pd.factorize(d.seller_id.astype(str));n=len(groups)
    sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=n) for j in range(4)])
    counts=np.bincount(codes,minlength=n);rng=np.random.default_rng(200322);boot=np.empty((5000,4))
    for j in range(0,5000,100):
        ix=rng.integers(0,n,size=(100,n));boot[j:j+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    mu=gains.mean(0);se=boot.std(0,ddof=1)
    q=float(np.quantile(np.max(abs((boot-mu)/np.where(se>0,se,1)),axis=1),.95));comparisons=[]
    for j,(c,r) in enumerate(contrasts):
        fg=[float(gains[fold==f,j].mean()) for f in range(1,6)]
        ci=[float(mu[j]-q*se[j]),float(mu[j]+q*se[j])]
        comparisons.append({"candidate":c,"reference":r,"gain":float(mu[j]),"fold_gains":fg,
            "positive_folds":int(np.sum(np.array(fg)>0)),"ci95_raw":np.quantile(boot[:,j],[.025,.975]).tolist(),
            "ci95_simultaneous_max_t":ci,"passes_vs_P12":bool(r=="P12" and mu[j]>=.03 and
                np.sum(np.array(fg)>0)>=4 and ci[0]>0)})
    u=y-p["S5"];v=y-p["new"];delta=abs(p["S5"]-p["new"])
    complement={"prediction_corr":corr(p["S5"],p["new"]),"residual_corr":corr(u,v),
        "loss_corr":corr(abs(u),abs(v)),"opposite_residual_sign_fraction":float(np.mean(u*v<0)),
        "mean_abs_prediction_difference":float(delta.mean()),"median_abs_prediction_difference":float(np.median(delta)),
        "p95_abs_prediction_difference":float(np.quantile(delta,.95)),"max_abs_prediction_difference":float(delta.max()),
        "mean_convexity_gain_vs_average_loss":float(((abs(u)+abs(v))/2-losses["blend"]).mean()),
        "mean_abs_blend_change_vs_S5":float(abs(p["blend"]-p["S5"]).mean())}
    rows=[]
    for seg,m in make_masks(d).items():
        if not m.any():continue
        for k in NAMES:rows.append({"segment":seg,"n":int(m.sum()),"model":k,
            "mae":float(losses[k][m].mean()),"gain_vs_S5":float((losses["S5"]-losses[k])[m].mean()),
            "gain_vs_P12":float((losses["P12"]-losses[k])[m].mean())})
    pd.DataFrame(rows).to_csv(OUT/"p20d_segments.csv",index=False,float_format="%.10f")
    result={"scores":{k:{"mae":float(v.mean()),"fold_mae":[float(v[fold==f].mean()) for f in range(1,6)]}
        for k,v in losses.items()},"comparisons":comparisons,"complementarity":complement,
        "bootstrap":{"replicates":5000,"seed":200322,"cluster":"seller_id","max_t_critical":q},
        "limitations":"OOF bootstrap conditions on fitted predictions; development folds have been reused."}
    (OUT/"p20d_analysis.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
