"""Audit descriptif de distributions empiriques, sans apprentissage."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import KFold

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SHA = "a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"

def main():
    start = time.perf_counter()
    path = ROOT / "data/train.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    d = pd.read_csv(path, usecols=["id","make","model","fuel","body_type","reg_year",
        "km","engine_l","price_mad","price_firm","seller_id","discount"])
    with np.load(ROOT/"research/campagne_p45/oof_aligned.npz", allow_pickle=False) as z:
        assert np.array_equal(z["id"], d.id.to_numpy(dtype=str))
        fold, pred = z["fold"].copy(), z["adaptive"].copy()
    with np.load(ROOT/"research/campagne_p36/oof_aligned.npz", allow_pickle=False) as z:
        assert np.array_equal(z["id"], d.id.to_numpy(dtype=str))
        assert np.array_equal(z["fold"], fold)
        assert np.array_equal(z["idx"], np.arange(len(d)))
        A, B, D = (z[k].copy() for k in ("A","B","D"))
    p = np.log(d.price_mad.where(d.price_mad>=1000,d.price_mad*1000).to_numpy(float))
    engine = np.log(d.engine_l.where(d.engine_l<=10,d.engine_l/1000).to_numpy(float))
    km = np.log1p(d.km.clip(lower=0).to_numpy(float))
    y = d.discount.to_numpy(float)
    assert np.isfinite(p).all() and np.isfinite(engine).all()
    flex = d.price_firm.eq(0).to_numpy()
    yr = d.reg_year.to_numpy(float)
    make, model, fuel, body, seller = (d[c].astype(str).to_numpy() for c in
        ("make","model","fuel","body_type","seller_id"))
    feats = np.full((len(d), 8), np.nan)
    tier = np.full(len(d), -1)
    support = np.zeros(len(d), int)
    used = np.zeros(len(d), int)
    for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(iv,np.flatnonzero(fold==j))
        groups = []
        for keys in ((make,model,fuel),(make,fuel,body),(fuel,body)):
            table = {}
            for i in it:
                table.setdefault(tuple(k[i] for k in keys),[]).append(i)
            groups.append((keys,{k:np.array(v) for k,v in table.items()}))
        for i in iv[flex[iv]]:
            refs = None
            for t,(keys,table) in enumerate(groups):
                ix = table.get(tuple(k[i] for k in keys),np.empty(0,int))
                ix = ix[(seller[ix]!=seller[i]) & (abs(yr[ix]-yr[i])<=3)]
                if len(ix)>=8:
                    refs=ix; tier[i]=t; break
            if refs is None: continue
            support[i]=len(refs)
            dist=abs(yr[refs]-yr[i])/3 + abs(engine[refs]-engine[i])/.3
            both=np.isfinite(km[refs]) & np.isfinite(km[i])
            dist += np.where(both,abs(km[refs]-km[i])/.7,
                             (np.isfinite(km[refs])!=np.isfinite(km[i])).astype(float))
            refs=refs[np.argsort(dist,kind="stable")[:40]]
            used[i]=len(refs)
            v=p[refs]; vn=v+np.log1p(-y[refs]/100)
            def percentile(a,x):
                return (np.sum(a<x)+.5*np.sum(a==x))/len(a)
            u=percentile(v,p[i]); un=percentile(vn,p[i])
            q10,q50,q90=np.quantile(v,[.1,.5,.9])
            skew=(q90+q10-2*q50)/(q90-q10) if q90>q10 else 0.
            lower=np.maximum(p[i]-v,0).mean()
            upper=np.maximum(v-p[i],0).mean()
            low=p[i]-v[v<p[i]]; high=v[v>p[i]]-p[i]
            rms_low=float(np.sqrt(np.mean(low**2))) if len(low) else 0.
            rms_high=float(np.sqrt(np.mean(high**2))) if len(high) else 0.
            feats[i]=u,skew,lower,upper,rms_low,rms_high,un-u,np.log1p(len(refs))
    valid=flex & (tier>=0)
    names=["percentile","asymetrie","distance_basse","distance_haute",
           "dispersion_basse","dispersion_haute","ecart_rangs_net","log_support"]
    # Support avant plafonnement pour ne pas rendre le dernier indicateur constant.
    feats[valid,7]=np.log1p(support[valid])
    # Contrôles descriptifs fixes, aucune régression ajustée.
    cells = np.column_stack([np.digitize(A,[-.15,.15]),np.digitize(D,[-.15,.15]),
        np.digitize(B,[.03,.08]),d.km.isna().astype(int),np.minimum(tier,2)])
    _,cell=np.unique(cells,axis=0,return_inverse=True)
    residual=y-pred
    def association(feature,outcome,mask):
        xx=[]; yy=[]; ii=[]
        for c in np.unique(cell[mask]):
            ix=np.flatnonzero(mask & (cell==c) & np.isfinite(feature))
            if len(ix)<20 or np.ptp(feature[ix])<1e-12 or np.ptp(outcome[ix])<1e-12: continue
            a=rankdata(feature[ix])/(len(ix)+1); b=rankdata(outcome[ix])/(len(ix)+1)
            xx.extend(a-a.mean()); yy.extend(b-b.mean()); ii.extend(ix)
        if len(ii)<20: return dict(n=0,rho=None,ci=None,fold_rho=[])
        x=np.asarray(xx); v=np.asarray(yy); ix=np.asarray(ii)
        rho=float(np.corrcoef(x,v)[0,1])
        codes,labels=pd.factorize(seller[ix]); ng=len(labels)
        sums=np.zeros((ng,3)); np.add.at(sums,codes,np.column_stack([x*v,x*x,v*v]))
        rng=np.random.default_rng(770077); draws=[]
        for _ in range(40):
            s=sums[rng.integers(0,ng,size=(100,ng))].sum(axis=1)
            draws.extend(s[:,0]/np.sqrt(s[:,1]*s[:,2]))
        alpha=.05/(2*16)
        fr=[]
        for j in range(1,6):
            m=fold[ix]==j
            fr.append(float(np.corrcoef(x[m],v[m])[0,1]) if m.sum()>2 else None)
        return dict(n=len(ix),rho=rho,ci=np.quantile(draws,[alpha,1-alpha]).tolist(),fold_rho=fr)
    associations={}
    for k,name in enumerate(names):
        associations[name]={label:association(feats[:,k],out,valid)
            for label,out in (("residu",residual),("erreur_absolue",abs(residual)))}
    def quant(v):
        return np.quantile(v,[0,.1,.25,.5,.75,.9,1]).tolist() if len(v) else []
    descriptions={name:quant(feats[valid,k]) for k,name in enumerate(names)}
    raw={}
    for k,name in enumerate(names):
        raw[name]={label:float(spearmanr(feats[valid,k],out[valid]).statistic)
            for label,out in (("residu",residual),("erreur_absolue",abs(residual)))}
    redundancy={name:{label:float(spearmanr(feats[valid,k],ref[valid]).statistic)
        for label,ref in (("A",A),("D",D))} for k,name in enumerate(names)}
    result=dict(n_flexible=int(flex.sum()),n_valid=int(valid.sum()),
        tier_counts=[int((tier==t).sum()) for t in (0,1,2,-1)],
        strict_support_median=float(np.median(support[tier==0])),
        quantiles_0_10_25_50_75_90_100=descriptions,raw_spearman=raw,
        correlations_A_D=redundancy,conditional=associations,seconds=time.perf_counter()-start)
    (OUT/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
