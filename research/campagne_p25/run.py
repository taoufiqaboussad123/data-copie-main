"""Nested S8 capacity search. Run from the repository root with python -B."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4" if key == "OMP_NUM_THREADS" else "1"
from pathlib import Path
import hashlib, json, sys, time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import KFold
from kit.data import DATA
from kit.research_missingness_local_20261213 import HGB_PARAMS
from research.campagne_01 import validation as val
from research.campagne_01.distribution import inner_splits
from research.campagne_p9 import run_lambda_screen as s5
from research.campagne_p20 import run_p20a as pa, run_p20d as pd20

OUT = Path(__file__).resolve().parent
SEED = 170319
TRAIN_SHA = "a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"
CONFIGS = [(15,25,10),(7,25,10),(23,25,10),(31,25,10),
           (15,10,10),(15,15,10),(15,40,10),(15,25,3),
           (15,25,5),(15,25,20),(23,15,5),(23,25,5)]
MODES = ("A","historical","diversified")
WEIGHTS = (.5,.25,.25)
DEADLINE = float("inf")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    if time.perf_counter() >= DEADLINE:
        raise TimeoutError("P25: budget de 2700 secondes atteint")

def features(tr, query, seed, inside, mode):
    check()
    q = query.copy(); q["discount"] = np.nan
    offset = pd20.OFFSET if mode == "diversified" else 0
    if mode in ("A","both"):
        x, v = val.features(tr, q, "deux", seed, False, inside)
        (a,b,g),(aq,bq,gq),_ = pa.ridge_components(tr,q,seed+37,3 if inside else 5)
        x,v=pa.attach(x,a,b,g,"S5_A_plus_B"),pa.attach(v,aq,bq,gq,"S5_A_plus_B")
        if mode=="both":
            x["marge_aux"]=g; v["marge_aux"]=gq
        return x,v
    x, v = pd20.features(tr,q,seed,inside,offset)
    x["marge_aux"], v["marge_aux"], _ = s5.ridge_lambda(tr,q,seed+37+offset,False,3 if inside else 5,1.)
    return x,v

def bundle(tr, query, fold, mode):
    """All auxiliary and residual-training data are local to this fit."""
    q=query.copy(); q["discount"]=np.nan
    offset = pd20.OFFSET if mode == "diversified" else 0
    x,v=features(tr,q,SEED+100*fold,False,mode)
    flex=np.flatnonzero(tr.price_firm.to_numpy()==0)
    subs=[]
    for j,(ia,ib) in enumerate(inner_splits(tr.iloc[flex],SEED+707+fold+offset,False,3)):
        ti=tr.iloc[flex[ia]].copy(); hi=tr.iloc[flex[ib]].copy()
        xf,xv=features(ti,hi,SEED+10000*fold+j,True,mode)
        subs.append((xf,xv,ti.discount.to_numpy(float),flex[ib]))
    return dict(x=x,v=v,subs=subs,flex=flex,y=tr.discount.to_numpy(float),
                firm=q.price_firm.to_numpy()==1,fold=fold)

def dense(x,v,freq):
    cats=list(x.select_dtypes(include=["object","string","category"]).columns)
    nums=[c for c in x.columns if c not in cats]
    enc=ColumnTransformer([
        ("num",SimpleImputer(strategy="median",add_indicator=True),nums),
        ("cat",OneHotEncoder(handle_unknown="ignore",min_frequency=freq,sparse_output=False),cats)
    ],sparse_threshold=0)
    return enc.fit_transform(x),enc.transform(v)

def matrices(b,freq):
    a,c=dense(b["x"],b["v"],freq)
    return (a,c,[( *dense(x,v,freq),y,idx) for x,v,y,idx in b["subs"]])

def fit(b,mats,config,curve=False):
    check()
    leaves,minimum,_=config
    a,c,subs=mats; f=b["fold"]; flex=b["flex"]; y=b["y"]
    cfg=dict(HGB_PARAMS,max_leaf_nodes=leaves,min_samples_leaf=minimum,random_state=SEED+f)
    m=HGB(**cfg).fit(a[flex],y[flex])
    base=np.maximum(0,m.predict(c)); base[b["firm"]]=0.
    trace=None
    if curve:
        steps={50,100,150,200,250,300}; vf=~b["firm"]
        train=list(m.staged_predict(a[flex])); valid=list(m.staged_predict(c))
        trace=[dict(iteration=i,train_mae=float(np.abs(y[flex]-np.maximum(0,train[i-1])).mean()),
                    validation_mae=float(np.abs(b["validation_y"][vf]-np.maximum(0,valid[i-1][vf])).mean()))
               for i in sorted(steps)]
    parts=[]
    for j,(ai,bi,yi,idx) in enumerate(subs):
        check()
        mi=HGB(**dict(HGB_PARAMS,max_leaf_nodes=leaves,min_samples_leaf=minimum,
                      random_state=SEED+f*1000+j)).fit(ai,yi)
        meta=b["subs"][j][1][val.cols].copy()
        meta["base_oof_prediction"]=np.maximum(0,mi.predict(bi)); meta.index=idx
        parts.append(meta)
    meta=pd.concat(parts).sort_index()
    assert np.array_equal(meta.index.to_numpy(),flex)
    return val.correction(meta,b["v"],y[flex],base,SEED+f),trace

def make_bundles(tr,q,fold):
    # A and historical use identical market and Ridge split schedules.
    # Compute their shared features once, keeping the exact branch columns.
    shared=bundle(tr,q,fold,"both")
    def branch(which):
        cols=["marge_aux"] if which=="A" else ["aux_A","aux_B"]
        def strip(x): return x.drop(columns=cols)
        return dict(shared,x=strip(shared["x"]),v=strip(shared["v"]),
            subs=[(strip(x),strip(v),y,idx) for x,v,y,idx in shared["subs"]])
    return [branch("A"),branch("historical"),bundle(tr,q,fold,"diversified")]

def predict(bs,config,curve=False):
    result=[]; trace=None
    for k,b in enumerate(bs):
        mat=matrices(b,config[2])
        p,t=fit(b,mat,config,curve and k==0)
        result.append(p)
        if t is not None: trace=t
    return np.average(result,axis=0,weights=WEIGHTS),trace

def evaluate(bs,configs,curve=False):
    result={}; trace=None
    # Reuse fitted fold-local encodings for all configurations with the same frequency.
    for freq in sorted({c[2] for c in configs}):
        mm=[matrices(b,freq) for b in bs]
        for cfg in (c for c in configs if c[2]==freq):
            preds=[]
            for k,(b,m) in enumerate(zip(bs,mm)):
                p,t=fit(b,m,cfg,curve and k==0 and cfg==CONFIGS[0])
                preds.append(p)
                if t is not None: trace=t
            result[cfg]=np.average(preds,axis=0,weights=WEIGHTS)
        del mm
    return result,trace

def main():
    global DEADLINE
    start=time.perf_counter(); DEADLINE=start+1950
    assert sha(DATA/"train.csv")==TRAIN_SHA
    if list(OUT.glob("fold_*.npz")) or (OUT/"run_info.json").exists():
        raise FileExistsError("P25 results already exist")
    d=pd.read_csv(DATA/"train.csv"); assert len(d)==5000 and d.id.is_unique
    y=d.discount.to_numpy(float)
    records=[]; times=[]; trace=None
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        check(); t0=time.perf_counter()
        with np.load(ROOT/f"research/campagne_p22/fold_{fold}.npz",allow_pickle=False) as z:
            assert np.array_equal(z["idx"],iv); ref=z["s8"].copy()
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q["discount"]=np.nan
        # Parity before any candidate selection; reuse this outer bundle for final prediction.
        outer=make_bundles(tr,q,fold)
        base,_=predict(outer,CONFIGS[0])
        parity=float(np.max(np.abs(base-ref)))
        if parity>1e-9: raise AssertionError(f"S8 parity fold {fold}: {parity}")
        print(f"fold {fold} parity {parity:.3g}, elapsed {time.perf_counter()-start:.1f}s",flush=True)
        inner=list(KFold(3,shuffle=True,random_state=250000+fold).split(tr))
        losses={c:[] for c in CONFIGS}
        for j,(ia,ib) in enumerate(inner):
            check()
            active=CONFIGS if j<2 else finalists
            iq=tr.iloc[ib].copy(); iq["discount"]=np.nan
            bs=make_bundles(tr.iloc[ia].copy(),iq,100+10*fold+j)
            take_curve=fold==1 and j==0
            if take_curve:
                for b in bs: b["validation_y"]=tr.discount.to_numpy(float)[ib]
            pp,tt=evaluate(bs,active,take_curve)
            if tt is not None: trace=tt
            for c,p in pp.items(): losses[c].extend(np.abs(tr.discount.to_numpy(float)[ib]-p).tolist())
            del bs,pp
            if j==1:
                ranked=sorted(CONFIGS,key=lambda c:(np.mean(losses[c]),CONFIGS.index(c)))
                finalists=[CONFIGS[0]]+[c for c in ranked if c!=CONFIGS[0]][:2]
        chosen=min(finalists,key=lambda c:(np.mean(losses[c]),CONFIGS.index(c)))
        pred,_=predict(outer,chosen)
        blend=(ref+pred)/2
        assert np.isfinite(pred).all() and (pred>=0).all()
        np.savez_compressed(OUT/f"fold_{fold}.npz",idx=iv,s8=ref,optimized=pred,blend=blend)
        records.append(dict(fold=fold,chosen=list(chosen),finalists=[list(c) for c in finalists],
            inner_mae={str(c):float(np.mean(v)) for c,v in losses.items()},
            inner_evaluations={str(c):len(v) for c,v in losses.items()},parity_max=parity))
        times.append(time.perf_counter()-t0)
        (OUT/"progress.json").write_text(json.dumps(dict(records=records,fold_seconds=times,
            learning_curve=trace,elapsed_seconds=time.perf_counter()-start),indent=2),encoding="utf-8")
        print(f"fold {fold} completed in {times[-1]:.1f}s, elapsed {time.perf_counter()-start:.1f}s",flush=True)
        del outer
    info=dict(seed=220319,inner_seed_rule="250000 + fold",configs=CONFIGS,records=records,
        fold_seconds=times,seconds=time.perf_counter()-start,learning_curve=trace,
        train_sha256=TRAIN_SHA,script_sha256=sha(Path(__file__)),protocol_sha256=sha(OUT/"PROTOCOLE.md"),
        reserved_seeds_used=[],ridge_alpha=1.5,external_data=False,pretrained=False,
        prior_interrupted_seconds_upper_bound=750,remaining_budget_at_start=1950)
    (OUT/"run_info.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
if __name__=="__main__":
    main()
