"""P21-A phase 1. Analyze archived OOF predictions without fitting models."""
from pathlib import Path
from itertools import combinations
import hashlib, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
ARCH=ROOT/"research/campagne_p20"
SEED=170319
BOOT_SEED=200323
N_BOOT=5000
TRAIN_SHA="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"
NAMES=("P12","P20A","P20D","A_D_50_50","equal_thirds")

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def corr(a,b):return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def masks(d):
    neg=d.price_firm.eq(0).to_numpy();km=d.km.isna().to_numpy();old=d.reg_year.le(2011).to_numpy()
    dealer=d.seller_type.eq("dealer").to_numpy()
    return {"all":np.ones(len(d),bool),"firm":~neg,"negotiable":neg,
        "neg_dealer":neg&dealer,"neg_private":neg&~dealer,"km_missing":km,"km_observed":~km,
        "old_le_2011":old,"recent_gt_2011":~old,"neg_old_no_km":neg&old&km,
        "neg_recent_no_km":neg&~old&km,"neg_km_observed":neg&~km}

def main():
    started=time.perf_counter();train=ROOT/"data/train.csv"
    assert sha(train)==TRAIN_SHA
    am=json.loads((ARCH/"p20a_summary.json").read_text(encoding="utf-8"))
    dm=json.loads((ARCH/"p20d_run.json").read_text(encoding="utf-8"))
    assert am["seed"]==dm["seed"]==SEED
    assert am["train_sha256"]==dm["train_sha256"]==TRAIN_SHA
    d=pd.read_csv(train,usecols=["id","discount","seller_id","price_firm","seller_type","km","reg_year"])
    assert len(d)==5000 and d.id.is_unique and d.id.notna().all()
    fid=np.empty(len(d),int)
    for j,(_,v) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(d),1):fid[v]=j
    def read(path,keys):
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z["idx"],np.arange(len(d))) and np.array_equal(z["fold"],fid)
            return {k:z[k].copy() for k in keys}
    a=read(ARCH/"p20a_oof_aligned.npz",("S5_Gnet","S5_A_plus_B","P12_50_50","S6_rank2"))
    b=read(ARCH/"p20d_oof.npz",("S5","new","blend","P12"))
    assert np.array_equal(a["S5_Gnet"],b["S5"]) and np.array_equal(a["P12_50_50"],b["P12"])
    assert np.allclose(a["P12_50_50"],(a["S5_Gnet"]+a["S6_rank2"])/2,rtol=0,atol=1e-12)
    assert np.allclose(b["blend"],(b["S5"]+b["new"])/2,rtol=0,atol=1e-12)
    p={"P12":b["P12"],"P20A":a["S5_A_plus_B"],"P20D":b["blend"]}
    p["A_D_50_50"]=(p["P20A"]+p["P20D"])/2
    p["equal_thirds"]=(p["P12"]+p["P20A"]+p["P20D"])/3
    assert all(np.isfinite(v).all() for v in p.values())
    assert all((v[d.price_firm.eq(1).to_numpy()]==0).all() for v in p.values())
    y=d.discount.to_numpy(float);loss={k:abs(y-v) for k,v in p.items()}
    pairs=list(combinations(NAMES,2))
    gains=np.column_stack([loss[r]-loss[c] for r,c in pairs])
    codes,groups=pd.factorize(d.seller_id.astype(str));n=len(groups)
    sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=n) for j in range(len(pairs))])
    counts=np.bincount(codes,minlength=n);rng=np.random.default_rng(BOOT_SEED);boot=np.empty((N_BOOT,len(pairs)))
    for j in range(0,N_BOOT,100):
        ix=rng.integers(0,n,size=(100,n));boot[j:j+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    mu=gains.mean(0);se=boot.std(0,ddof=1)
    q=float(np.quantile(np.max(abs((boot-mu)/np.where(se>0,se,1)),axis=1),.95))
    comparisons=[];complement=[]
    for j,(r,c) in enumerate(pairs):
        fg=[float(gains[fid==f,j].mean()) for f in range(1,6)]
        comparisons.append({"reference":r,"candidate":c,"gain":float(mu[j]),"fold_gains":fg,
            "positive_folds":int(np.sum(np.array(fg)>0)),"ci95_raw":np.quantile(boot[:,j],[.025,.975]).tolist(),
            "ci95_simultaneous_max_t":[float(mu[j]-q*se[j]),float(mu[j]+q*se[j])]})
        u=y-p[r];v=y-p[c];delta=abs(p[r]-p[c])
        complement.append({"first":r,"second":c,"residual_corr":corr(u,v),"loss_corr":corr(abs(u),abs(v)),
            "prediction_corr":corr(p[r],p[c]),"opposite_residual_sign_fraction":float(np.mean(u*v<0)),
            "mean_abs_prediction_difference":float(delta.mean()),
            "half_blend_gain_vs_mean_loss":float(((abs(u)+abs(v))/2-abs((u+v)/2)).mean())})
    rows=[]
    for seg,m in masks(d).items():
        if not m.any():continue
        for k in NAMES:rows.append({"segment":seg,"n":int(m.sum()),"model":k,"mae":float(loss[k][m].mean()),
            "gain_vs_P12":float((loss["P12"]-loss[k])[m].mean())})
    pd.DataFrame(rows).to_csv(OUT/"p21a_segments.csv",index=False,float_format="%.10f")
    scores={k:{"mae":float(v.mean()),"fold_mae":[float(v[fid==f].mean()) for f in range(1,6)]} for k,v in loss.items()}
    result={"phase":1,"seed":SEED,"n":len(d),"train_sha256":TRAIN_SHA,
        "alignment":{"row_indices_unique":True,"folds_match_KFold":True,"shared_witnesses_exact":True,
            "ids_reconstructed_from_official_train":True,"archives_contain_ids":False},
        "scores":scores,"comparisons":comparisons,"complementarity":complement,
        "bootstrap":{"replicates":N_BOOT,"seed":BOOT_SEED,"cluster":"seller_id","family":"10 pairwise contrasts","max_t_critical":q},
        "elapsed_seconds":time.perf_counter()-started,"training":False,"reserved_used":[]}
    (OUT/"p21a_analysis.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    np.savez_compressed(OUT/"p21a_fixed_oof.npz",idx=np.arange(len(d)),fold=fid,**p)
    print(json.dumps({"scores":scores,"vs_P12":[c for c in comparisons if c["reference"]=="P12"],
        "A_D":next(c for c in complement if c["first"]=="P20A" and c["second"]=="P20D"),
        "elapsed_seconds":result["elapsed_seconds"]},indent=2),flush=True)

if __name__=="__main__":main()
