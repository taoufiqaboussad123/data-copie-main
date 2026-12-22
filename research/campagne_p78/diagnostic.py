"""Diagnostic descriptif P78, sans ajustement de modèle."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SHA="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"

def norm(s):
    return (s.fillna("").astype(str).str.normalize("NFKD")
        .str.encode("ascii",errors="ignore").str.decode("ascii").str.lower()
        .str.replace(r"[^a-z0-9]+"," ",regex=True).str.strip()).to_numpy()

def main():
    start=time.perf_counter()
    path=ROOT/"data/train.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    cols=pd.read_csv(path,nrows=0).columns
    opts=[c for c in cols if c.startswith("opt_")]
    use=["id","make","model","version","reg_year","km","engine_l","fuel",
         "gearbox","body_type","price_mad","price_firm","city","lat","lon",
         "seller_id","seller_type","discount"]+opts
    d=pd.read_csv(path,usecols=use)
    with np.load(ROOT/"research/campagne_p45/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        fold=z["fold"].copy(); pred=z["adaptive"].copy()
    with np.load(ROOT/"research/campagne_p36/oof_aligned.npz",allow_pickle=False) as z:
        assert np.array_equal(z["id"],d.id.to_numpy(dtype=str))
        assert np.array_equal(z["fold"],fold)
        A=z["A"].copy()
    y=d.discount.to_numpy(float); e=y-pred
    year=d.reg_year.to_numpy(float); km=d.km.to_numpy(float)
    eng=d.engine_l.where(d.engine_l<=10,d.engine_l/1000).to_numpy(float)
    price=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000).to_numpy(float)
    assert np.all(eng>0) and np.all(price>0)
    seller=d.seller_id.fillna("__missing__").to_numpy(str)
    text={c:norm(d[c]) for c in ("make","model","version","fuel","gearbox","body_type","city")}
    eq=lambda c,i,j: (text[c][i]==text[c][j]) & (text[c][i]!="")
    lat=np.deg2rad(d.lat.to_numpy(float)); lon=np.deg2rad(d.lon.to_numpy(float))
    equipment=d[opts].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    key=pd.DataFrame({c:text[c] for c in ("make","model","fuel","gearbox")})
    key["year"]=year
    levels=[[] for _ in range(4)]
    for _,g in key.groupby(["make","model","fuel","gearbox"],sort=False):
        ix=g.index.to_numpy()
        if len(ix)<2 or any(key.loc[ix[0],c]=="" for c in ("make","model","fuel","gearbox")): continue
        a,b=np.triu_indices(len(ix),1); i,j=ix[a],ix[b]
        keep=(abs(year[i]-year[j])<=2)&(seller[i]!=seller[j])
        i,j=i[keep],j[keep]
        if not len(i): continue
        levels[0].append(np.column_stack([i,j]))
        samekm=np.isfinite(km[i])==np.isfinite(km[j])
        dk=np.where(np.isfinite(km[i]) & np.isfinite(km[j]),abs(km[i]-km[j]),0.)
        de=abs(np.log(eng[i]/eng[j])); dp=abs(np.log(price[i]/price[j]))
        m1=(abs(year[i]-year[j])<=1)&eq("body_type",i,j)&(de<=np.log(1.2))&samekm&(dk<=30000)
        levels[1].append(np.column_stack([i[m1],j[m1]]))
        m2=m1&(year[i]==year[j])&eq("version",i,j)&eq("city",i,j)&(dp<=np.log(1.15))&(dk<=10000)
        levels[2].append(np.column_stack([i[m2],j[m2]]))
        ii,jj=i[m2],j[m2]
        hav=np.sin((lat[ii]-lat[jj])/2)**2+np.cos(lat[ii])*np.cos(lat[jj])*np.sin((lon[ii]-lon[jj])/2)**2
        dist=6371*2*np.arcsin(np.sqrt(np.clip(hav,0,1)))
        obs=np.isfinite(equipment[ii])&np.isfinite(equipment[jj])
        mismatch=((equipment[ii]!=equipment[jj])&obs).sum(1)
        m3=(dp[m2]<=np.log(1.05))&(dist<=1)&(dk[m2]<=2000)&(de[m2]<=np.log(1.05))&(obs.sum(1)>=8)&(mismatch<=1)
        levels[3].append(np.column_stack([ii[m3],jj[m3]]))

    flex=d.price_firm.eq(0).to_numpy()
    target=flex & (year<=2011) & ~np.isfinite(km)
    assert target.sum()==492
    def summarize(pair):
        if not len(pair): return {"pairs":0,"ads":0}
        i,j=pair.T; nodes=np.unique(pair)
        deg=np.bincount(pair.ravel(),minlength=len(d))
        w=(1/deg[i]+1/deg[j])/2; w=w/w.sum()
        dy=y[i]-y[j]; dp=pred[i]-pred[j]; dr=e[i]-e[j]
        def mean(x): return float(w@x)
        out=dict(pairs=len(i),ads=len(nodes),sellers=len(np.unique(seller[nodes])),
            same_fold=int((fold[i]==fold[j]).sum()),
            mean_abs_y=mean(abs(dy)),median_abs_y=float(np.median(abs(dy))),
            mean_abs_pred=mean(abs(dp)),mean_abs_residual=mean(abs(dr)),
            mean_sq_y=mean(dy**2),mean_sq_pred=mean(dp**2),
            mean_sq_residual=mean(dr**2),cross=mean(2*dp*dr))
        assert abs(out["mean_sq_y"]-out["mean_sq_pred"]-out["mean_sq_residual"]-out["cross"])<1e-8
        # Les composantes sont construites sur les identités vendeur, pas sur les lignes.
        s,labels=pd.factorize(np.r_[seller[i],seller[j]])
        n=len(i); ng=len(labels)
        graph=coo_matrix((np.ones(n),(s[:n],s[n:])),shape=(ng,ng))
        nc,components=connected_components(graph,directed=False)
        c=components[s[:n]]; counts=np.bincount(c,minlength=nc)
        out["seller_components"]=int(nc);out["largest_component_pair_share"]=float(counts.max()/n)
        # Bootstrap du contraste pondéré avec poids de degré figés, conditionnel aux liens.
        out["ci95_abs_residual_components"]=None
        if nc>=10 and counts.max()/n<=.25:
            sw=np.bincount(c,weights=w,minlength=nc)
            sv=np.bincount(c,weights=w*abs(dr),minlength=nc)
            rng=np.random.default_rng(780078); draws=[]
            for _ in range(30):
                z=rng.integers(0,nc,size=(100,nc))
                draws.extend(sv[z].sum(1)/sw[z].sum(1))
            out["ci95_abs_residual_components"]=np.quantile(draws,[.025,.975]).tolist()
        leave=[]
        for f in range(1,6):
            take=fold[i]!=f
            if take.any(): leave.append(float((w[take]@abs(dr[take]))/w[take].sum()))
        out["abs_residual_leave_fold_range"]=[min(leave),max(leave)] if leave else None
        return out
    results={}
    for name,parts in zip(("L0","L1","L2","L3"),levels):
        pair=np.concatenate(parts) if parts else np.empty((0,2),int)
        i,j=pair.T
        sf=fold[i]==fold[j]
        degree=np.bincount(pair.ravel(),minlength=len(d))
        degree_summary=dict(
            ads_with_neighbor=int((degree>0).sum()),
            ads_flexible_with_neighbor=int((flex&(degree>0)).sum()),
            target_with_neighbor=int((target&(degree>0)).sum()),
            median_positive_degree=float(np.median(degree[degree>0])) if len(pair) else None)
        subsets={"all":np.ones(len(i),bool),"both_flexible":flex[i]&flex[j],
                 "both_target":target[i]&target[j],"both_km_missing":~np.isfinite(km[i])&~np.isfinite(km[j])}
        results[name]={"coverage":degree_summary}
        for sub,mask in subsets.items():
            raw=pair[mask]; a,b=raw.T
            results[name][sub]=dict(all_pairs=len(raw),
                all_mean_abs_y=float(abs(y[a]-y[b]).mean()) if len(raw) else None,
                same_fold=summarize(pair[mask&sf]))

    # Sous-populations prédéfinies par les variables observées, sur le segment cible.
    t=d.loc[target].copy(); t["A"]=A[target]; t["fold"]=fold[target]
    t["e"]=e[target]; t["p"]=price[target]; t["year"]=year[target]
    def top_other(col,n):
        v=t[col].fillna("__absent__").astype(str)
        top=v.value_counts().head(n).index
        return v.where(v.isin(top),"autres")
    t["marque"]=top_other("make",6);t["modele"]=top_other("model",8)
    t["ville"]=top_other("city",6);t["vendeur"]=t.seller_type.fillna("absent")
    t["age"]=pd.cut(t.year,[-np.inf,2005,2008,2011],labels=["≤2005","2006–08","2009–11"]).astype(str)
    t["prix"]=pd.cut(t.p,[-np.inf,50000,100000,150000,np.inf],labels=["≤50k","50–100k","100–150k",">150k"]).astype(str)
    t["relatif"]=pd.cut(t.A,[-np.inf,-.15,.15,np.inf],labels=["bas","central","haut"]).astype(str)
    dimensions=[["marque"],["modele"],["ville"],["vendeur"],["age"],["prix"],["relatif"],
                ["age","relatif"],["marque","vendeur"],["ville","vendeur"],["modele","relatif"]]
    rows=[]; contrasts=[]
    for dims in dimensions:
        for key,g in t.groupby(dims,observed=True,dropna=False):
            if not isinstance(key,tuple): key=(key,)
            fold_medians=[]
            for f,h in g.groupby("fold"):
                if len(h)>=3: fold_medians.append(float(h.discount.median()))
            rows.append(dict(dimensions=" × ".join(dims),group=" | ".join(map(str,key)),n=len(g),
                q10=float(g.discount.quantile(.1)),median=float(g.discount.median()),
                q90=float(g.discount.quantile(.9)),p_zero=float(g.discount.eq(0).mean()),
                p_03=float(g.discount.eq(.3).mean()),mae=float(abs(g.e).mean()),
                residual_median=float(g.e.median()),residual_mean=float(g.e.mean()),
                folds_ge3=len(fold_medians),
                fold_median_range=max(fold_medians)-min(fold_medians) if len(fold_medians)>=2 else np.nan))
            other=t.loc[~t.index.isin(g.index)]
            fold_diff_y=[]; fold_diff_zero=[]; fold_diff_e=[]
            for f in range(1,6):
                a=g[g.fold.eq(f)]; b=other[other.fold.eq(f)]
                if min(len(a),len(b))<8: continue
                fold_diff_y.append(float(a.discount.median()-b.discount.median()))
                fold_diff_zero.append(float(a.discount.eq(0).mean()-b.discount.eq(0).mean()))
                fold_diff_e.append(float(a.e.median()-b.e.median()))
            contrasts.append(dict(dimensions=" × ".join(dims),group=" | ".join(map(str,key)),
                n=len(g),folds_ge8=len(fold_diff_y),
                delta_median_y=json.dumps(fold_diff_y),delta_zero=json.dumps(fold_diff_zero),
                delta_median_residual=json.dumps(fold_diff_e),
                same_sign_y=max(sum(v>0 for v in fold_diff_y),sum(v<0 for v in fold_diff_y)),
                same_sign_residual=max(sum(v>0 for v in fold_diff_e),sum(v<0 for v in fold_diff_e))))
    pd.DataFrame(rows).to_csv(OUT/"sous_populations.csv",index=False,encoding="utf-8")
    pd.DataFrame(contrasts).to_csv(OUT/"contrastes_plis.csv",index=False,encoding="utf-8")
    summary=dict(n=len(d),target=int(target.sum()),s11_mae=float(abs(e).mean()),
        target_mae=float(abs(e[target]).mean()),target_median_residual=float(np.median(e[target])),
        levels=results,seconds=time.perf_counter()-start)
    (OUT/"results.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print("Terminé",round(summary["seconds"],2),"s")

if __name__=="__main__": main()
