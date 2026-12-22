"""P20-C: nested low-rank Nystroem quantile regression, official training data only."""
from pathlib import Path
import hashlib, json, time, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from kit.data import DATA
from kit.research_missingness_local_20261213 import HGB_PARAMS, prep_dense
from research.campagne_01 import validation as val
from research.campagne_p9 import run_lambda_screen as s5

OUT=Path(__file__).resolve().parent
SEED=170319
ALPHAS=(0.0001,0.001)
RANK=128
MAX_SECONDS=1200
TRAIN_SHA="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"

def features(tr,va,seed,inside):
    x,b=val.features(tr,va,"deux",seed,False,inside)
    a,c,_=s5.ridge_lambda(tr,va,seed+37,False,3 if inside else 5,1.)
    x["marge_aux"]=a;b["marge_aux"]=c
    return x,b

def kernel_map(x,b,flex,seed):
    cats=list(x.select_dtypes(include=["object","string","category"]).columns)
    nums=[k for k in x.columns if k not in cats]
    prep=ColumnTransformer([
        ("num",make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler()),nums),
        ("cat",OneHotEncoder(handle_unknown="ignore",min_frequency=10,sparse_output=True),cats)
    ],transformer_weights={"num":1/np.sqrt(max(1,len(nums))),"cat":1/np.sqrt(max(1,len(cats)))},
        sparse_threshold=1.0)
    a=prep.fit_transform(x.iloc[flex]);q=prep.transform(b)
    rng=np.random.default_rng(seed); ix=rng.choice(a.shape[0],size=min(512,a.shape[0]),replace=False)
    dist=euclidean_distances(a[ix],squared=True)
    upper=dist[np.triu_indices(len(ix),1)];positive=upper[upper>0]
    if not len(positive): raise ValueError("All training distances are zero")
    med=float(np.median(positive));gamma=1/med
    mapper=Nystroem(kernel="rbf",gamma=gamma,n_components=min(RANK,a.shape[0]),random_state=seed)
    z=mapper.fit_transform(a);zq=mapper.transform(q)
    return z,zq,gamma

def quantile_fit(z,y,zq,alpha,deadline):
    remaining=deadline-time.perf_counter()
    if remaining<=0: raise TimeoutError("P20-C budget reached")
    model=QuantileRegressor(quantile=.5,alpha=alpha,solver="highs",
        solver_options={"time_limit":min(120.,remaining)})
    with warnings.catch_warnings():
        warnings.simplefilter("error",RuntimeWarning)
        warnings.simplefilter("error",ConvergenceWarning)
        model.fit(z,y)
    return np.maximum(0,model.predict(zq)),int(np.count_nonzero(model.coef_))

def main():
    started=time.perf_counter();deadline=started+MAX_SECONDS
    path=DATA/"train.csv";assert hashlib.sha256(path.read_bytes()).hexdigest()==TRAIN_SHA
    d=pd.read_csv(path);assert len(d)==5000 and d.id.is_unique
    y=d.discount.to_numpy(float);splits=list(KFold(5,shuffle=True,random_state=SEED).split(d))
    fid=np.empty(len(d),int)
    for j,(_,v) in enumerate(splits,1):fid[v]=j
    with np.load(OUT/"p20a_oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["idx"],np.arange(len(d))) and np.array_equal(z["fold"],fid)
        ref=z["P12_50_50"].copy()
    pred={k:np.full(len(d),np.nan) for k in ("S5_base","kernel","blend")};pred["P12"]=ref
    records=[];inner_records=[]
    for fold,(itr,iva) in enumerate(splits,1):
        t0=time.perf_counter();tr=d.iloc[itr].copy();va=d.iloc[iva].copy();va["discount"]=np.nan
        scores={alpha:[] for alpha in ALPHAS}
        for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=320319+fold).split(tr)):
            if time.perf_counter()>deadline:raise TimeoutError("P20-C budget reached")
            ti=tr.iloc[ia].copy();vi=tr.iloc[ib].copy();truth=vi.discount.to_numpy(float).copy();vi["discount"]=np.nan
            x,b=features(ti,vi,SEED+10000*fold+j,True)
            flex=np.flatnonzero(ti.price_firm.to_numpy()==0)
            z,zq,gamma=kernel_map(x,b,flex,420319+100*fold+j)
            for alpha in ALPHAS:
                p,nz=quantile_fit(z,ti.discount.to_numpy(float)[flex],zq,alpha,deadline)
                p[vi.price_firm.to_numpy()==1]=0.
                score=float(np.mean(abs(truth-p)));scores[alpha].append(score)
                inner_records.append({"fold":fold,"inner":j+1,"alpha":alpha,"mae":score,
                    "gamma":gamma,"nonzero":nz})
        alpha=min(ALPHAS,key=lambda a:(np.mean(scores[a]),-a))
        x,b=features(tr,va,SEED+100*fold,False)
        flex=np.flatnonzero(tr.price_firm.to_numpy()==0)
        # The paired S5 witness uses exactly its historical main HGB.
        a,c=prep_dense(x,b)
        hgb=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+fold))
        hgb.fit(a[flex],tr.discount.to_numpy(float)[flex]);base=np.maximum(0,hgb.predict(c))
        base[va.price_firm.to_numpy()==1]=0.
        z,zq,gamma=kernel_map(x,b,flex,420319+100*fold+99)
        p,nz=quantile_fit(z,tr.discount.to_numpy(float)[flex],zq,alpha,deadline)
        p[va.price_firm.to_numpy()==1]=0.
        pred["S5_base"][iva]=base;pred["kernel"][iva]=p;pred["blend"][iva]=(p+ref[iva])/2
        records.append({"fold":fold,"alpha":alpha,"gamma":gamma,"nonzero":nz,
            "inner_mae":{str(k):float(np.mean(v)) for k,v in scores.items()},
            "seconds":time.perf_counter()-t0})
        np.savez_compressed(OUT/"p20c_progress.npz",idx=np.arange(len(d)),fold=fid,**pred)
        (OUT/"p20c_progress.json").write_text(json.dumps({"completed":fold,"folds":records,
            "inner":inner_records,"elapsed_seconds":time.perf_counter()-started},indent=2),encoding="utf-8")
        print(json.dumps({"fold":fold,"alpha":alpha,"seconds":round(records[-1]["seconds"],1),
            "mae":{k:round(float(np.mean(abs(y[iva]-v[iva]))),6) for k,v in pred.items()}}),flush=True)
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez_compressed(OUT/"p20c_oof.npz",idx=np.arange(len(d)),fold=fid,**pred)
    pd.DataFrame(inner_records).to_csv(OUT/"p20c_inner_scores.csv",index=False)
    (OUT/"p20c_run.json").write_text(json.dumps({"seed":SEED,"rank":RANK,"alphas":ALPHAS,
        "folds":records,"elapsed_seconds":time.perf_counter()-started,"train_sha256":TRAIN_SHA,
        "reserved_used":[],"external_data":False,"pretrained":False},indent=2),encoding="utf-8")

if __name__=="__main__":main()
