"""Postprocess P20-A OOF; rebuild only outer-fold Ridge diagnostics, no HGB fits."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from kit.data import DATA
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from research.campagne_01 import decote as dec
from research.campagne_01.distribution import inner_splits
from research.campagne_p20.run_p20a import SEED, BOOT_SEED, N_BOOT, make_masks

OUT=Path(__file__).resolve().parent
NAMES=("S5_Gnet","S5_Gnet_plus_B","S5_A_plus_B","S6_rank2","P12_50_50")
CAND=("S5_Gnet_plus_B","S5_A_plus_B")

def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None

def external_components(train,query,seed):
    # Only query predictions are needed for this diagnostic. Same designs,
    # targets, folds and Ridge settings as the predictive pipeline.
    z,w=dec.normalized(train,"deux"),dec.normalized(query,"deux")
    xf,xq=dec.design(train),dec.design(query)
    lp=np.log(z.price_mad.to_numpy(float));d=train.discount.to_numpy(float)
    targets=np.column_stack((lp,np.log1p(-d/100),np.log(z.price_mad.to_numpy(float)*(1-d/100))))
    preds=[]
    for ia,_ in inner_splits(train,seed,False,5):
        enc=DictVectorizer();a=enc.fit_transform([xf[k] for k in ia]);b=enc.transform(xq)
        preds.append(Ridge(alpha=1.5,solver="lsqr",tol=1e-6).fit(a,targets[ia]).predict(b))
    p=np.mean(preds,axis=0);lq=np.log(w.price_mad.to_numpy(float))
    return lq-p[:,0],-p[:,1],lq-p[:,2]

def main():
    started=time.perf_counter(); df=pd.read_csv(DATA/"train.csv"); y=df.discount.to_numpy(float)
    folds=list(KFold(5,shuffle=True,random_state=SEED).split(df)); fid=np.empty(len(df),int)
    for j,(_,v) in enumerate(folds,1): fid[v]=j
    with np.load(OUT/"p20a_oof_predictions.npz",allow_pickle=False) as z:
        assert np.array_equal(z["idx"],np.arange(len(df)))
        pred={k:z[k].copy() for k in NAMES}
    assert all(np.isfinite(p).all() for p in pred.values())
    assert np.allclose(pred["P12_50_50"],(pred["S5_Gnet"]+pred["S6_rank2"])/2,atol=1e-12)
    # Older progress writers could assign fold labels in concatenation order.
    # The aligned archive is authoritative; prediction arrays were always indexed by row.
    np.savez_compressed(OUT/"p20a_oof_aligned.npz",idx=np.arange(len(df)),fold=fid,**pred)
    A=np.empty(len(df));B=np.empty(len(df));G=np.empty(len(df));err=[]
    for j,(tr,va) in enumerate(folds,1):
        query=df.iloc[va].copy();query["discount"]=np.nan
        if time.perf_counter()-started>14:
            raise TimeoutError("Ridge diagnostic budget reached; full OOF predictions remain archived")
        a,b,g=external_components(df.iloc[tr].copy(),query,SEED+100*j+37)
        A[va],B[va],G[va]=a,b,g;err.append(float(np.max(abs(g-a-b))))
    np.savez_compressed(OUT/"p20a_aux_oof.npz",idx=np.arange(len(df)),fold=fid,A=A,B=B,G_net=G)
    losses={k:np.abs(y-p) for k,p in pred.items()}
    contrasts=[(c,ref) for ref in ("S5_Gnet","P12_50_50") for c in CAND]
    gains=np.column_stack([losses[ref]-losses[c] for c,ref in contrasts])
    codes,uniques=pd.factorize(df.seller_id.astype(str)); ngrp=len(uniques)
    sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=ngrp) for j in range(gains.shape[1])])
    counts=np.bincount(codes,minlength=ngrp);rng=np.random.default_rng(BOOT_SEED)
    boot=np.empty((N_BOOT,len(contrasts)))
    for k in range(0,N_BOOT,100):
        draw=rng.integers(0,ngrp,size=(min(100,N_BOOT-k),ngrp))
        boot[k:k+len(draw)]=sums[draw].sum(1)/counts[draw].sum(1)[:,None]
    means=gains.mean(0); se=boot.std(0,ddof=1)
    max_t=np.max(np.abs((boot-means)/np.where(se>0,se,1)),axis=1)
    q=float(np.quantile(max_t,.95))
    comparisons=[]
    for j,(c,ref) in enumerate(contrasts):
        fg=[float(gains[fid==f,j].mean()) for f in range(1,6)]
        comparisons.append({"candidate":c,"reference":ref,"gain":float(means[j]),
            "fold_gains":fg,"positive_folds":int(np.sum(np.array(fg)>0)),
            "ci95_raw":np.quantile(boot[:,j],[.025,.975]).tolist(),
            "ci95_simultaneous_max_t":[float(means[j]-q*se[j]),float(means[j]+q*se[j])],
            "passes_preregistered_vs_S5":bool(ref=="S5_Gnet" and means[j]>=.03 and
                np.sum(np.array(fg)>0)>=4 and means[j]-q*se[j]>0)})
    rows=[]
    for seg,m in make_masks(df).items():
        if not m.any(): continue
        for name in NAMES:
            rows.append({"segment":seg,"n":int(m.sum()),"model":name,
                "mae":float(losses[name][m].mean()),
                "gain_vs_s5":float((losses["S5_Gnet"]-losses[name])[m].mean()),
                "gain_vs_p12":float((losses["P12_50_50"]-losses[name])[m].mean())})
    pd.DataFrame(rows).to_csv(OUT/"p20a_segment_gains.csv",index=False,float_format="%.10f")
    stability={}
    for c in CAND:
        d=np.abs(pred[c]-pred["S5_Gnet"]); u=y-pred[c];v=y-pred["S5_Gnet"]
        stability[c]={"mean_abs_change":float(d.mean()),"median_abs_change":float(np.median(d)),
            "p95_abs_change":float(np.quantile(d,.95)),"max_abs_change":float(d.max()),
            "prediction_correlation":corr(pred[c],pred["S5_Gnet"]),
            "opposite_residual_sign_fraction":float(np.mean(u*v<0)),
            "absolute_loss_correlation":corr(abs(u),abs(v))}
    component={"A_mean":float(A.mean()),"B_mean":float(B.mean()),"A_std":float(A.std()),
        "B_std":float(B.std()),"G_std":float(G.std()),"corr_A_B":corr(A,B),
        "corr_A_G":corr(A,G),"corr_B_G":corr(B,G),
        "corr_B_discount":corr(B,y),"corr_A_discount":corr(A,y),
        "max_abs_G_minus_A_plus_B":float(np.max(abs(G-A-B))),
        "quantiles_A":np.quantile(A,[0,.25,.5,.75,1]).tolist(),
        "quantiles_B":np.quantile(B,[0,.25,.5,.75,1]).tolist(),
        "folds":[{"fold":j,"corr_A_B":corr(A[fid==j],B[fid==j]),
            "A_std":float(A[fid==j].std()),"B_std":float(B[fid==j].std()),
            "identity_max_abs":float(err[j-1])} for j in range(1,6)]}
    result={"seed":SEED,"n":len(df),"scores":{k:float(v.mean()) for k,v in losses.items()},
        "comparisons":comparisons,"bootstrap":{"replicates":N_BOOT,"seed":BOOT_SEED,
        "cluster":"seller_id","simultaneous_family":"4 contrasts: 2 candidates x 2 witnesses",
        "max_t_critical":q},"prediction_stability":stability,"components":component,
        "elapsed_analysis_seconds":time.perf_counter()-started,"reserved_splits_used":[],
        "note":"CIs condition on OOF predictions; folds and sellers are not independent model refits."}
    (OUT/"p20a_analysis.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
