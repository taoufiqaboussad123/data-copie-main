"""P20-B paired analysis of saved OOF predictions, no model fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from kit.data import DATA
from research.campagne_p20.run_p20a import make_masks

OUT=Path(__file__).resolve().parent
NAMES=("P12","no_correction","partition_1","partition_2","diverse")
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def main():
    d=pd.read_csv(DATA/"train.csv"); y=d.discount.to_numpy(float)
    with np.load(OUT/"p20b_oof.npz",allow_pickle=False) as z:
        fold=z["fold"].copy(); p={k:z[k].copy() for k in NAMES}
        assert np.array_equal(z["idx"],np.arange(len(d)))
    assert all(np.isfinite(v).all() for v in p.values())
    assert np.allclose(p["diverse"],(p["P12"]+p["partition_1"]+p["partition_2"])/3,rtol=0,atol=1e-12)
    loss={k:abs(y-v) for k,v in p.items()}
    g=np.column_stack([loss["P12"]-loss[k] for k in ("no_correction","diverse")])
    codes,groups=pd.factorize(d.seller_id.astype(str)); n=len(groups)
    sums=np.column_stack([np.bincount(codes,weights=g[:,j],minlength=n) for j in range(2)])
    counts=np.bincount(codes,minlength=n); rng=np.random.default_rng(200320); boot=np.empty((5000,2))
    for j in range(0,5000,100):
        ix=rng.integers(0,n,size=(100,n));boot[j:j+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    mean=g.mean(0); se=boot.std(0,ddof=1); q=float(np.quantile(np.max(abs((boot-mean)/se),axis=1),.95))
    comparisons={}
    for j,k in enumerate(("no_correction","diverse")):
        fg=[float(g[fold==f,j].mean()) for f in range(1,6)]
        ci=[float(mean[j]-q*se[j]),float(mean[j]+q*se[j])]
        comparisons[k]={"gain":float(mean[j]),"fold_gains":fg,"positive_folds":int(np.sum(np.array(fg)>0)),
            "ci95_raw":np.quantile(boot[:,j],[.025,.975]).tolist(),"ci95_simultaneous_max_t":ci,
            "passes":bool(mean[j]>=.03 and np.sum(np.array(fg)>0)>=4 and ci[0]>0)}
    variants=np.stack([p[k] for k in ("P12","partition_1","partition_2")])
    sd=variants.std(0,ddof=1); correction=variants-p["no_correction"]
    variance={"mean_prediction_sd":float(sd.mean()),"median_prediction_sd":float(np.median(sd)),
        "p95_prediction_sd":float(np.quantile(sd,.95)),"max_prediction_sd":float(sd.max()),
        "mean_prediction_variance":float(np.mean(sd**2)),
        "mean_abs_correction":float(abs(correction).mean()),
        "pairwise_prediction_corr":[corr(variants[i],variants[j]) for i,j in ((0,1),(0,2),(1,2))],
        "pairwise_loss_corr":[corr(abs(y-variants[i]),abs(y-variants[j])) for i,j in ((0,1),(0,2),(1,2))],
        "diverse_vs_P12_mean_abs":float(abs(p["diverse"]-p["P12"]).mean()),
        "mae_sd_across_internal_partitions":float(np.std([loss[k].mean() for k in ("P12","partition_1","partition_2")],ddof=1)),
        "by_outer_fold":[{"fold":f,"mean_prediction_sd":float(sd[fold==f].mean()),
            "mean_prediction_variance":float((sd[fold==f]**2).mean())} for f in range(1,6)]}
    scores={k:{"mae":float(v.mean()),"fold_mae":[float(v[fold==f].mean()) for f in range(1,6)]} for k,v in loss.items()}
    segments=[]
    for seg,m in make_masks(d).items():
        if not m.any():continue
        for k in NAMES:
            segments.append({"segment":seg,"n":int(m.sum()),"model":k,"mae":float(loss[k][m].mean()),
                "gain_vs_p12":float((loss["P12"]-loss[k])[m].mean())})
    pd.DataFrame(segments).to_csv(OUT/"p20b_segments.csv",index=False,float_format="%.10f")
    result={"seed":170319,"scores":scores,"comparisons":comparisons,"variance":variance,
        "bootstrap":{"replicates":5000,"seed":200320,"cluster":"seller_id","max_t_critical":q},
        "limitations":"Three internal partitions on one fixed outer split; bootstrap conditional on OOF predictions."}
    (OUT/"p20b_analysis.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
