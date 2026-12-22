"""P20-D. Diversify S5 partition seeds while fixing estimator seeds."""
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from kit.data import DATA
from kit.research_features import add_features, add_relative_price, HGB_PARAMS
from kit.research_four_hypotheses import price_aux_fit, price_model_features
from kit.research_missingness_local_20261213 import prep_dense
from research.campagne_01 import validation as val
from research.campagne_01 import decote as dec
from research.campagne_p9 import run_lambda_screen as s5

OUT=Path(__file__).resolve().parent
SEED=170319
OFFSET=1000003
MAX_SECONDS=1200
TRAIN_SHA="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"

def features(tr,va,seed,inside,offset):
    """Match historical features, changing only KFold seeds."""
    z,w=dec.normalized(tr,"deux"),dec.normalized(va,"deux")
    n=3 if inside else 5
    split_seed=seed if inside else seed+37
    pf=np.full(len(z),np.nan);pv=[]
    for j,(ia,ib) in enumerate(KFold(n,shuffle=True,random_state=split_seed+offset).split(z)):
        model_seed=seed+31*j+1 if inside else seed+j+1
        p,m=price_aux_fit(z.iloc[ia],z.iloc[ib],model_seed)
        pf[ib]=p
        q=price_model_features(w)
        cats=list(q.select_dtypes(include=["object","string","category"]).columns)
        for col,levels in zip(cats,m.booster_.pandas_categorical):
            vals=q[col].astype("string");lev=pd.Index(levels)
            q[col]=pd.Categorical(vals.where(vals.isin(lev),pd.NA),categories=lev)
        pv.append(m.predict(q))
    assert np.isfinite(pf).all()
    x,b=add_features(z,("age_price",)),add_features(w,("age_price",))
    x,b=add_relative_price(z,w,x,b)
    x["market_log_price_gap_oof"]=np.log1p(z.price_mad.to_numpy(float))-pf
    b["market_log_price_gap_oof"]=np.log1p(w.price_mad.to_numpy(float))-np.mean(pv,axis=0)
    for frame,raw in ((x,tr),(b,va)):
        for col in ("price_mad","engine_l"):
            frame[col+"_original"]=raw[col].to_numpy()
            frame[col+"_format"]=(frame[col]!=frame[col+"_original"]).astype(int)
    return x,b

def fit_s5(tr,va,fold,offset,deadline):
    if time.perf_counter()>deadline:raise TimeoutError("P20-D budget reached")
    rs=SEED+100*fold
    x,b=features(tr,va,rs,False,offset)
    x["marge_aux"],b["marge_aux"],_=s5.ridge_lambda(tr,va,rs+37+offset,False,5,1.)
    a,c=prep_dense(x,b);flex=np.flatnonzero(tr.price_firm.to_numpy()==0)
    m=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold))
    m.fit(a[flex],tr.discount.to_numpy(float)[flex])
    base=np.maximum(0,m.predict(c));base[va.price_firm.to_numpy()==1]=0.
    parts=[]
    splits=KFold(3,shuffle=True,random_state=SEED+707+fold+offset).split(tr.iloc[flex])
    for j,(ia,ib) in enumerate(splits):
        if time.perf_counter()>deadline:raise TimeoutError("P20-D budget reached")
        tri=tr.iloc[flex[ia]].copy();hoi=tr.iloc[flex[ib]].copy();hoi["discount"]=np.nan
        inner_seed=SEED+10000*fold+j
        xf,xv=features(tri,hoi,inner_seed,True,offset)
        xf["marge_aux"],xv["marge_aux"],_=s5.ridge_lambda(tri,hoi,inner_seed+37+offset,False,3,1.)
        ai,bi=prep_dense(xf,xv)
        mi=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold*1000+j))
        mi.fit(ai,tri.discount.to_numpy(float));p=np.maximum(0,mi.predict(bi))
        meta=xv[val.cols].copy();meta["base_oof_prediction"]=p;meta.index=flex[ib];parts.append(meta)
    meta=pd.concat(parts).sort_index();assert np.array_equal(meta.index.to_numpy(),flex)
    return val.correction(meta,b,tr.discount.to_numpy(float)[flex],base,SEED+fold)

def main():
    started=time.perf_counter();deadline=started+MAX_SECONDS
    path=DATA/"train.csv";assert hashlib.sha256(path.read_bytes()).hexdigest()==TRAIN_SHA
    d=pd.read_csv(path);assert len(d)==5000 and d.id.is_unique
    splits=list(KFold(5,shuffle=True,random_state=SEED).split(d));fid=np.empty(len(d),int)
    for j,(_,v) in enumerate(splits,1):fid[v]=j
    with np.load(OUT/"p20a_oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["idx"],np.arange(len(d))) and np.array_equal(z["fold"],fid)
        old=z["S5_Gnet"].copy();ref=z["P12_50_50"].copy()
    pred={"S5":old,"P12":ref,"new":np.full(len(d),np.nan),"blend":np.full(len(d),np.nan)}
    times=[];parity=None
    for fold,(itr,iva) in enumerate(splits,1):
        t0=time.perf_counter();tr=d.iloc[itr].copy();va=d.iloc[iva].copy();va["discount"]=np.nan
        if fold==1:
            canonical=fit_s5(tr,va,fold,0,deadline)
            parity=float(np.max(abs(canonical-old[iva])))
            if parity>1e-9:raise AssertionError(f"S5 parity failed: {parity}")
        pred["new"][iva]=fit_s5(tr,va,fold,OFFSET,deadline)
        pred["blend"][iva]=(old[iva]+pred["new"][iva])/2
        times.append(time.perf_counter()-t0)
        np.savez_compressed(OUT/"p20d_progress.npz",idx=np.arange(len(d)),fold=fid,**pred)
        (OUT/"p20d_progress.json").write_text(json.dumps({"completed":fold,"fold_seconds":times,
            "parity_fold1":parity,"elapsed_seconds":time.perf_counter()-started},indent=2),encoding="utf-8")
        y=d.discount.to_numpy(float)[iva]
        print(json.dumps({"fold":fold,"seconds":round(times[-1],1),"parity":parity,
            "mae":{k:round(float(abs(y-v[iva]).mean()),6) for k,v in pred.items()}}),flush=True)
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez_compressed(OUT/"p20d_oof.npz",idx=np.arange(len(d)),fold=fid,**pred)
    (OUT/"p20d_run.json").write_text(json.dumps({"seed":SEED,"partition_offset":OFFSET,
        "fold_seconds":times,"parity_fold1":parity,"elapsed_seconds":time.perf_counter()-started,
        "train_sha256":TRAIN_SHA,"reserved_used":[],"external_data":False,"pretrained":False},indent=2),encoding="utf-8")

if __name__=="__main__":main()
