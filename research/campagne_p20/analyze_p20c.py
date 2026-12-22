"""P20-C OOF analysis without model fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from kit.data import DATA
from research.campagne_p20.run_p20a import make_masks

OUT=Path(__file__).resolve().parent
NAMES=("S5_base","kernel","P12","blend")
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def main():
    d=pd.read_csv(DATA/"train.csv");y=d.discount.to_numpy(float)
    with np.load(OUT/"p20c_oof.npz",allow_pickle=False) as z:
        assert np.array_equal(z["idx"],np.arange(len(d)))
        fold=z["fold"].copy();p={k:z[k].copy() for k in NAMES}
    assert all(np.isfinite(v).all() for v in p.values())
    assert np.allclose(p["blend"],(p["P12"]+p["kernel"])/2,rtol=0,atol=1e-12)
    loss={k:abs(y-v) for k,v in p.items()}
    gains=np.column_stack([loss["P12"]-loss[k] for k in ("kernel","blend")])
    codes,groups=pd.factorize(d.seller_id.astype(str));n=len(groups)
    sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=n) for j in range(2)])
    counts=np.bincount(codes,minlength=n);rng=np.random.default_rng(200321);boot=np.empty((5000,2))
    for j in range(0,5000,100):
        ix=rng.integers(0,n,size=(100,n));boot[j:j+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    mu=gains.mean(0);se=boot.std(0,ddof=1)
    q=float(np.quantile(np.max(abs((boot-mu)/np.where(se>0,se,1)),axis=1),.95))
    comp={}
    for j,k in enumerate(("kernel","blend")):
        fg=[float(gains[fold==f,j].mean()) for f in range(1,6)]
        ci=[float(mu[j]-q*se[j]),float(mu[j]+q*se[j])]
        comp[k]={"gain_vs_P12":float(mu[j]),"fold_gains":fg,"positive_folds":int(np.sum(np.array(fg)>0)),
            "ci95_raw":np.quantile(boot[:,j],[.025,.975]).tolist(),"ci95_simultaneous_max_t":ci,
            "passes":bool(mu[j]>=.03 and np.sum(np.array(fg)>0)>=4 and ci[0]>0)}
    u=y-p["kernel"];v=y-p["P12"];delta=abs(p["kernel"]-p["P12"])
    complementary={"residual_corr_kernel_P12":corr(u,v),"loss_corr_kernel_P12":corr(abs(u),abs(v)),
        "prediction_corr_kernel_P12":corr(p["kernel"],p["P12"]),"opposite_residual_sign_fraction":float(np.mean(u*v<0)),
        "mean_abs_prediction_difference":float(delta.mean()),"median_abs_prediction_difference":float(np.median(delta)),
        "p95_abs_prediction_difference":float(np.quantile(delta,.95)),
        "kernel_gain_vs_S5_base":float((loss["S5_base"]-loss["kernel"]).mean())}
    rows=[]
    for seg,m in make_masks(d).items():
        if not m.any():continue
        for k in NAMES:rows.append({"segment":seg,"n":int(m.sum()),"model":k,
            "mae":float(loss[k][m].mean()),"gain_vs_P12":float((loss["P12"]-loss[k])[m].mean())})
    pd.DataFrame(rows).to_csv(OUT/"p20c_segments.csv",index=False,float_format="%.10f")
    scores={k:{"mae":float(v.mean()),"fold_mae":[float(v[fold==f].mean()) for f in range(1,6)]} for k,v in loss.items()}
    out={"scores":scores,"comparisons":comp,"complementarity":complementary,
        "bootstrap":{"replicates":5000,"seed":200321,"cluster":"seller_id","max_t_critical":q},
        "limitations":"Intervals condition on OOF predictions; the development folds have been reused in earlier campaigns."}
    (OUT/"p20c_analysis.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2),flush=True)

if __name__=="__main__":main()
