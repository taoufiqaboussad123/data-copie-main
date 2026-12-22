"""Fiabilité entre vendeurs des voisins P45, calcul descriptif hors pli."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def main():
    start=time.perf_counter()
    path=ROOT/"data/train.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"
    d=pd.read_csv(path,usecols=["id","discount","price_firm","city","lat","lon","seller_id"])
    with np.load(ROOT/"research/campagne_p45/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        fold=z["fold"].copy(); s9=z["s9"].copy(); s11=z["adaptive"].copy()
    n=np.zeros(len(d),int); ns=n.copy(); ne=np.full(len(d),np.nan); se=ne.copy()
    for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(iv,np.flatnonzero(fold==j))
        tr=d.iloc[it]; q=d.iloc[iv]
        for city,pos in q.groupby("city").indices.items():
            ref=tr[tr.city.eq(city)&tr.price_firm.eq(0)]
            if ref.empty: continue
            qq=q.iloc[pos]; values=ref.discount.to_numpy(float)
            dist=np.hypot(qq.lat.to_numpy()[:,None]-ref.lat.to_numpy(),
                          qq.lon.to_numpy()[:,None]-ref.lon.to_numpy())
            allowed=(dist<.04)&(qq.seller_id.to_numpy()[:,None]!=ref.seller_id.to_numpy())
            order=np.argsort(dist,axis=1,kind="stable")
            ranked=np.take_along_axis(allowed,order,axis=1)
            ranked &= np.cumsum(ranked,axis=1)<=20
            mask=np.zeros_like(allowed); np.put_along_axis(mask,order,ranked,axis=1)
            for k,p in enumerate(pos):
                ix=np.flatnonzero(mask[k]); ii=iv[p]
                n[ii]=len(ix)
                if not len(ix) or qq.iloc[k].price_firm!=0: continue
                sv=ref.seller_id.to_numpy()[ix]; vv=values[ix]
                codes,labels=pd.factorize(sv); ng=len(labels); ns[ii]=ng
                counts=np.bincount(codes); ne[ii]=len(ix)**2/(counts@counts)
                if ng>=2:
                    deviations=np.bincount(codes,weights=vv-vv.mean())
                    se[ii]=np.sqrt(ng/(ng-1)*np.sum(deviations**2))/len(ix)
                delta=.5*len(ix)/(len(ix)+5)*(vv.mean()-values.mean())
                assert abs(np.clip(s9[ii]+delta,0,100)-s11[ii])<1e-10
    flex=d.price_firm.eq(0).to_numpy()
    benefit=abs(d.discount.to_numpy()-s9)-abs(d.discount.to_numpy()-s11)
    delta=s11-s9
    ok=flex & (ns>=2) & np.isfinite(se)
    nb=np.select([n<5,n<10,n<20],[0,1,2],default=3)
    db=np.searchsorted([.5,1,2,4],abs(delta))
    cell=nb*10+db*2+(delta>=0).astype(int)
    def conditional(mask):
        xx=[]; yy=[]; ids=[]
        for c in np.unique(cell[mask]):
            ix=np.flatnonzero(mask&(cell==c))
            if len(ix)<20 or np.ptp(se[ix])<1e-10: continue
            u=rankdata(se[ix])/(len(ix)+1); v=rankdata(benefit[ix])/(len(ix)+1)
            xx.extend(u-u.mean()); yy.extend(v-v.mean()); ids.extend(ix)
        if len(ids)<3: return None,None
        return float(np.corrcoef(xx,yy)[0,1]),(np.array(xx),np.array(yy),np.array(ids))
    rho,parts=conditional(ok)
    def ci_by(keys,x,y):
        codes,labels=pd.factorize(keys); ng=len(labels)
        sums=np.zeros((ng,3)); np.add.at(sums,codes,np.column_stack([x*y,x*x,y*y]))
        rng=np.random.default_rng(760077); draws=[]
        for _ in range(100):
            z=sums[rng.integers(0,ng,size=(100,ng))].sum(1)
            draws.extend(z[:,0]/np.sqrt(z[:,1]*z[:,2]))
        return np.quantile(draws,[.025,.975]).tolist()
    if parts:
        x,y,ix=parts
        block=(d.city.astype(str)+"|"+np.floor(d.lat/.04).astype(str)+"|"+
               np.floor(d.lon/.04).astype(str)).to_numpy()
        cis={"seller":ci_by(d.seller_id.astype(str).to_numpy()[ix],x,y),
             "spatial_004":ci_by(block[ix],x,y)}
    else: cis={}; ix=np.array([],int)
    edges=np.quantile(se[ok],[.25,.5,.75]) if ok.any() else []
    bins=np.searchsorted(edges,se)
    quart=[dict(n=int((ok&(bins==k)).sum()),
        mean_gain=float(benefit[ok&(bins==k)].mean()) if np.any(ok&(bins==k)) else None,
        mean_neighbors=float(n[ok&(bins==k)].mean()) if np.any(ok&(bins==k)) else None)
        for k in range(4)]
    result=dict(flexible=int(flex.sum()),at_least_two_neighbor_sellers=int(ok.sum()),
        single_neighbor_seller=int((flex&(ns==1)).sum()),
        median_effective_sellers=float(np.nanmedian(ne[flex])) if flex.any() else None,
        conditional_rho=rho,conditional_n=len(ix),ci95_fixed_ranks=cis,
        fold_rho=[conditional(ok&(fold==j))[0] for j in range(1,6)],
        se_quartiles=quart,seconds=time.perf_counter()-start)
    (OUT/"geo.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
