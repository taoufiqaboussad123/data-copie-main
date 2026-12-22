"""Évaluation appariée des deux découpages, sans ajustement."""
from research.campagne_p44.run import CPU, ROOT
from pathlib import Path
import hashlib
import itertools
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
SEEDS=(730001,730002)
NAMES=("S11","P55","P48","ensemble")
PAIRS=list(itertools.combinations(range(4),2))

def main():
    start=time.perf_counter()
    assert json.loads((OUT/"status.json").read_text(encoding="utf8"))["state"]=="complete"
    path=ROOT/"data/train.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"
    d=pd.read_csv(path,usecols=["id","discount","seller_id","seller_type","price_firm","reg_year","km"])
    n=len(d); y=d.discount.to_numpy(float)
    losses=[]; folds=[]; predictions=[]
    for seed in SEEDS:
        pred=np.full((n,4),np.nan); fs=np.zeros(n,int)
        for j,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=seed).split(d),1):
            with np.load(OUT/f"fold_{seed}_{j}.npz",allow_pickle=False) as z:
                assert np.array_equal(z["idx"],iv)
                assert np.array_equal(z["id"],d.id.iloc[iv].to_numpy(dtype=str))
                pred[iv]=z["pred"]; fs[iv]=j
        assert np.isfinite(pred).all() and (fs>0).all()
        predictions.append(pred); folds.append(fs); losses.append(abs(y[:,None]-pred))
    loss=np.stack(losses,axis=1)  # observation, seed, model
    loss=np.concatenate([loss,loss.mean(axis=1,keepdims=True)],axis=1)
    gain=np.stack([loss[:,:,i]-loss[:,:,j] for i,j in PAIRS],axis=2)
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels)
    sums=np.zeros((ng,3,6))
    np.add.at(sums,codes,gain)
    counts=np.bincount(codes,minlength=ng)
    rng=np.random.default_rng(730073)
    draws=[]
    with threadpool_limits(limits=1):
        for _ in range(200):
            ix=rng.integers(0,ng,size=(50,ng))
            draws.append(sums[ix].sum(axis=1)/counts[ix].sum(axis=1)[:,None,None])
    draws=np.concatenate(draws)
    alpha=.05/(2*18)
    ci=np.quantile(draws,[alpha,1-alpha],axis=0)
    result={"seeds":list(SEEDS),"cpu_affinity":CPU,"bootstrap_draws":10000,
        "global_ci":"Bonferroni 18 comparaisons, conditionnel aux prédictions",
        "by_seed":{},"segments":{}}
    for k,label in enumerate([str(s) for s in SEEDS]+["moyenne_pertes"]):
        rec={"mae":dict(zip(NAMES,loss[:,k,:].mean(axis=0).tolist())),"comparisons":{}}
        for m,(i,j) in enumerate(PAIRS):
            item={"gain":float(gain[:,k,m].mean()),"ci":ci[:,k,m].tolist()}
            if k<2:
                item["fold_gain"]=[float(gain[folds[k]==f,k,m].mean()) for f in range(1,6)]
            rec["comparisons"][NAMES[i]+"_vers_"+NAMES[j]]=item
        if k<2:
            rec["fold_mae"]=[dict(zip(NAMES,loss[folds[k]==f,k,:].mean(axis=0).tolist()))
                             for f in range(1,6)]
        result["by_seed"][label]=rec
    target=(d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()).to_numpy()
    masks={"old_flex_missing":target,"other_flexible":d.price_firm.eq(0).to_numpy()&~target,
           "firm":d.price_firm.eq(1).to_numpy(),"dealer":d.seller_type.eq("dealer").to_numpy(),
           "private":d.seller_type.eq("private").to_numpy(),"km_missing":d.km.isna().to_numpy()}
    for label,mask in masks.items():
        result["segments"][label]=dict(n=int(mask.sum()),
            mae_mean_losses=dict(zip(NAMES,loss[mask,2,:].mean(axis=0).tolist())),
            gains_vs_s11=dict(zip(NAMES[1:],(loss[mask,2,0,None]-loss[mask,2,1:]).mean(axis=0).tolist())),
            contribution_vs_s11=dict(zip(NAMES[1:],(loss[mask,2,0,None]-loss[mask,2,1:]).sum(axis=0).tolist())))
        result["segments"][label]["contribution_vs_s11"]={k:v/n for k,v in
            result["segments"][label]["contribution_vs_s11"].items()}
    result["seconds_analysis"]=time.perf_counter()-start
    (OUT/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    np.savez_compressed(OUT/"oof_aligned.npz",id=d.id.to_numpy(dtype=str),
                        pred=np.stack(predictions),fold=np.stack(folds),seeds=SEEDS)
    print(json.dumps({k:v["mae"] for k,v in result["by_seed"].items()},indent=2))

if __name__=="__main__": main()
