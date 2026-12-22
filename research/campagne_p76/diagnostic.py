"""Audit descriptif des marchés et lots de saisie, sans modèle ajusté."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SHA="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"

def rankcorr(x,y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0: return None
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])

def main():
    start=time.perf_counter()
    path=ROOT/"data/train.csv"; assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    cols=["id","make","model","reg_year","km","price_mad","price_firm","city",
          "seller_id","seller_type","post_month","ad_weekday","ad_hour",
          "n_photos","title_length","desc_length","discount"]
    d=pd.read_csv(path,usecols=cols); assert len(d)==5000 and d.id.is_unique
    with np.load(ROOT/"research/campagne_p45/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        fold=z["fold"].copy(); base=z["adaptive"].copy()
    for j,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(iv,np.flatnonzero(fold==j))
    r=d.discount.to_numpy(float)-base
    p=d.price_mad.to_numpy(float); p=np.where(p<1000,p*1000,p)
    assert np.all(p>0)
    flex=d.price_firm.eq(0).to_numpy()
    hhi=np.full(len(d),np.nan); count=np.zeros(len(d),int); sellers=np.zeros(len(d),int)
    # Comparables come only from the other four folds.
    for j in range(1,6):
        train=d.loc[(fold!=j)&flex]
        groups={k:g for k,g in train.groupby(["city","make","model"],dropna=False)}
        for i in np.flatnonzero((fold==j)&flex):
            row=d.iloc[i]; ref=groups.get((row.city,row.make,row.model))
            if ref is None: continue
            ref=ref.loc[ref.seller_id.ne(row.seller_id)&ref.reg_year.sub(row.reg_year).abs().le(3)]
            n=len(ref); count[i]=n
            if n:
                shares=ref.seller_id.value_counts().to_numpy()/n
                sellers[i]=len(shares); hhi[i]=shares@shares
    eligible=flex&(count>=5)&(sellers>=2)
    # Rank association within fixed count, seller-type and age cells.
    bins=np.select([count<10,count<20],[0,1],default=2)
    cells=pd.DataFrame(dict(n=bins,type=d.seller_type,old=d.reg_year.le(2011))).astype(str).agg("|".join,axis=1).to_numpy()
    def cond(mask):
        xx=[]; yy=[]; idx=[]
        for c in np.unique(cells[mask]):
            ix=np.flatnonzero(mask&(cells==c))
            if len(ix)<12 or np.ptp(hhi[ix])<1e-12: continue
            u=rankdata(hhi[ix])/(len(ix)+1); v=rankdata(r[ix])/(len(ix)+1)
            xx.extend(u-u.mean()); yy.extend(v-v.mean()); idx.extend(ix)
        if len(idx)<3: return None,np.array([]),np.array([]),np.array([],int)
        return float(np.corrcoef(xx,yy)[0,1]),np.array(xx),np.array(yy),np.array(idx)
    cr,x,y,ix=cond(eligible)
    rng=np.random.default_rng(760076)
    ci=None
    if len(ix):
        codes,labels=pd.factorize(d.seller_id.iloc[ix].astype(str)); ng=len(labels)
        sums=np.zeros((ng,3)); np.add.at(sums,codes,np.column_stack([x*y,x*x,y*y]))
        draws=[]
        for _ in range(100):
            s=sums[rng.integers(0,ng,size=(100,ng))].sum(axis=1)
            draws.extend(s[:,0]/np.sqrt(s[:,1]*s[:,2]))
        ci=np.quantile(draws,[.025,.975]).tolist()
    market=dict(n_flexible=int(flex.sum()),n_at_least_5=int((flex&(count>=5)).sum()),
        n_eligible=int(eligible.sum()),n_used=len(ix),hhi_median=float(np.nanmedian(hhi[eligible])) if eligible.any() else None,
        raw_rho=rankcorr(hhi[eligible],r[eligible]),conditional_rho=cr,ci95_fixed_ranks=ci,
        fold_rho=[cond(eligible&(fold==j))[0] for j in range(1,6)],
        count_rho=rankcorr(count[flex],r[flex]),
        high_hhi=int((eligible&(hhi>=.5)).sum()),low_hhi=int((eligible&(hhi<=.25)).sum()))
    # Pairs share a validation fold, so neither target was seen by S11.
    price_bin=np.searchsorted(np.quantile(np.log(p),[.2,.4,.6,.8]),np.log(p))
    cell=pd.DataFrame(dict(seller=d.seller_id,fold=fold,city=d.city,
        old=d.reg_year.le(2011),price=price_bin)).astype(str).agg("|".join,axis=1)
    pairs=[]; strata=[]
    for _,g in d.loc[flex].groupby(cell[flex],sort=False):
        ids=g.index.to_numpy()
        if len(ids)<2: continue
        a,b=np.triu_indices(len(ids),1); a,b=ids[a],ids[b]
        keep=d.model.to_numpy()[a]!=d.model.to_numpy()[b]
        if keep.any():
            pairs.extend(zip(a[keep],b[keep])); strata.append(ids)
    pair=np.array(pairs,dtype=int)
    if len(pair):
        u,v=pair.T; diff=abs(r[u]-r[v])
        time_sig=d[["post_month","ad_weekday","ad_hour"]].astype(str).agg("|".join,axis=1)
        template=pd.DataFrame(dict(time=time_sig,photos=d.n_photos,
            title=np.floor(d.title_length/5),desc=np.floor(d.desc_length/20))).astype(str).agg("|".join,axis=1)
        def contrast(sig):
            same=sig[u]==sig[v]
            if not same.any() or same.all(): return None
            return float(diff[same].mean()-diff[~same].mean())
        batch={}
        for name,series in [("time",time_sig),("time_and_format",template)]:
            sig=series.to_numpy(); same=sig[u]==sig[v]; obs=contrast(sig); null=[]
            for _ in range(999):
                sh=sig.copy()
                for ids in strata: sh[ids]=rng.permutation(sig[ids])
                val=contrast(sh)
                if val is not None: null.append(val)
            null=np.array(null)
            batch[name]=dict(same_pairs=int(same.sum()),
                sellers=int(d.seller_id.iloc[u[same]].nunique()),
                contrast=obs,null_mean=float(null.mean()) if len(null) else None,
                null_ci95=np.quantile(null,[.025,.975]).tolist() if len(null) else None,
                permutation_p=float((1+np.sum(abs(null-null.mean())>=abs(obs-null.mean())))/(1+len(null)))
                    if obs is not None and len(null) else None)
        batch["total_pairs"]=len(pair)
    else: batch={"total_pairs":0}
    result=dict(market=market,batch=batch,seconds=time.perf_counter()-start)
    (OUT/"diagnostic.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
