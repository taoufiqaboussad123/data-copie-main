"""P20-B. Vary only residual cross-fitting partitions of P12."""
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from kit.data import DATA
from kit.research_missingness_local_20261213 import HGB_PARAMS, prep_dense
from research.campagne_01 import validation as val
from research.campagne_01.distribution import inner_splits
from research.campagne_p9 import run_lambda_screen as s5
from research.campagne_p10 import run_rank2_screen as s6

OUT=Path(__file__).resolve().parent
SEED=170319
OFFSETS=(0,100003,200006)
MAX_SECONDS=1200
TRAIN_SHA="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"

def outer_models(tr,va,fold):
    rs=SEED+100*fold
    x,b=val.features(tr,va,"deux",rs,False,False)
    m5,v5,_=s5.ridge_lambda(tr,va,rs+37,False,5,1.)
    m6,v6,_=s6.ridge_factorized(tr,va,rs+37,False,5)
    flex=np.flatnonzero(tr.price_firm.to_numpy()==0)
    bases=[]; queries=[]
    for mf,mv in ((m5,v5),(m6,v6)):
        xf=x.copy();q=b.copy();xf["marge_aux"]=mf;q["marge_aux"]=mv
        a,c=prep_dense(xf,q)
        model=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold))
        model.fit(a[flex],tr.discount.to_numpy(float)[flex])
        pred=np.maximum(0,model.predict(c));pred[va.price_firm.to_numpy()==1]=0.
        bases.append(pred);queries.append(q)
    return bases,queries,flex

def correctors(tr,va,fold,bases,queries,flex,offset):
    parts=[[],[]]
    for j,(ia,ib) in enumerate(inner_splits(tr.iloc[flex],SEED+707+fold+offset,False,3)):
        tri=tr.iloc[flex[ia]].copy();hoi=tr.iloc[flex[ib]].copy();hoi["discount"]=np.nan
        rs=SEED+10000*fold+j
        x,b=val.features(tri,hoi,"deux",rs,False,True)
        m5,v5,_=s5.ridge_lambda(tri,hoi,rs+37,False,3,1.)
        m6,v6,_=s6.ridge_factorized(tri,hoi,rs+37,False,3)
        for k,(mf,mv) in enumerate(((m5,v5),(m6,v6))):
            xf=x.copy();q=b.copy();xf["marge_aux"]=mf;q["marge_aux"]=mv
            a,c=prep_dense(xf,q)
            model=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold*1000+j))
            model.fit(a,tri.discount.to_numpy(float))
            p=np.maximum(0,model.predict(c))
            meta=q[val.cols].copy();meta["base_oof_prediction"]=p;meta.index=flex[ib]
            parts[k].append(meta)
    out=[]
    for k in range(2):
        meta=pd.concat(parts[k]).sort_index()
        assert np.array_equal(meta.index.to_numpy(),flex)
        out.append(val.correction(meta,queries[k],tr.discount.to_numpy(float)[flex],bases[k],SEED+fold))
    return out

def main():
    t0=time.perf_counter(); path=DATA/"train.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==TRAIN_SHA
    df=pd.read_csv(path);assert len(df)==5000 and df.id.is_unique
    y=df.discount.to_numpy(float).copy()
    splits=list(KFold(5,shuffle=True,random_state=SEED).split(df));fid=np.empty(len(df),int)
    for j,(_,v) in enumerate(splits,1):fid[v]=j
    with np.load(OUT/"p20a_oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["idx"],np.arange(len(df))) and np.array_equal(z["fold"],fid)
        ref5=z["S5_Gnet"].copy();ref6=z["S6_rank2"].copy();ref=z["P12_50_50"].copy()
    assert np.allclose(ref,(ref5+ref6)/2,rtol=0,atol=1e-12)
    names=("P12","no_correction","partition_1","partition_2","diverse")
    pred={k:np.full(len(df),np.nan) for k in names};pred["P12"]=ref.copy()
    fold_times=[];parity=None
    for fold,(itr,iva) in enumerate(splits,1):
        start=time.perf_counter()
        if start-t0>MAX_SECONDS:raise TimeoutError("P20-B budget reached")
        tr=df.iloc[itr].copy();va=df.iloc[iva].copy();va["discount"]=np.nan
        bases,queries,flex=outer_models(tr,va,fold)
        pred["no_correction"][iva]=(bases[0]+bases[1])/2
        if fold==1:
            canonical=correctors(tr,va,fold,bases,queries,flex,0)
            parity=[float(np.max(abs(canonical[0]-ref5[iva]))),float(np.max(abs(canonical[1]-ref6[iva])))]
            if max(parity)>1e-9:raise AssertionError(f"Canonical S5/S6 parity failed {parity}")
        for offset,key in zip(OFFSETS[1:],("partition_1","partition_2")):
            corr=correctors(tr,va,fold,bases,queries,flex,offset)
            pred[key][iva]=(corr[0]+corr[1])/2
            if time.perf_counter()-t0>MAX_SECONDS:raise TimeoutError("P20-B budget reached")
        pred["diverse"][iva]=(ref[iva]+pred["partition_1"][iva]+pred["partition_2"][iva])/3
        fold_times.append(time.perf_counter()-start)
        np.savez_compressed(OUT/"p20b_progress.npz",idx=np.arange(len(df)),fold=fid,**pred)
        (OUT/"p20b_progress.json").write_text(json.dumps({"completed":fold,"fold_seconds":fold_times,
            "parity_fold1":parity,"elapsed_seconds":time.perf_counter()-t0},indent=2),encoding="utf-8")
        print(json.dumps({"fold":fold,"seconds":round(fold_times[-1],1),"elapsed":round(time.perf_counter()-t0,1),
            "mae":{k:round(float(np.mean(abs(y[iva]-p[iva]))),6) for k,p in pred.items()}}),flush=True)
    assert all(np.isfinite(p).all() for p in pred.values())
    np.savez_compressed(OUT/"p20b_oof.npz",idx=np.arange(len(df)),fold=fid,**pred)
    (OUT/"p20b_run.json").write_text(json.dumps({"seed":SEED,"offsets":OFFSETS,"fold_seconds":fold_times,
        "elapsed_seconds":time.perf_counter()-t0,"parity_fold1":parity,"train_sha256":TRAIN_SHA,
        "reserved_used":[],"external_data":False,"pretrained":False},indent=2),encoding="utf-8")

if __name__=="__main__":main()
