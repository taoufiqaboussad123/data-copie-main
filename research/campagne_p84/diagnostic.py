"""Audit monétaire descriptif et permutations conditionnelles, sans modèle."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
MULT=np.array([100.,500.,1000.,5000.])
NAMES=[f"{v}:{int(m)}:{c}" for v in ("D","Pnet") for m in MULT for c in ("1MAD","arrondi")]

def distance(v):
    return abs(v[None,:]-MULT[:,None]*np.rint(v[None,:]/MULT[:,None]))

def hits(p,y):
    d=p*y/100
    out=[]
    for v in (d,p-d):
        dist=distance(v)
        out.extend((dist<=1+1e-7,dist<=p[None,:]/2000+1e-7))
    # Ordre final : montant, multiple, critère.
    return np.concatenate([np.stack(out[:2],axis=1),
                           np.stack(out[2:],axis=1)],axis=0).reshape(16,len(p))

def holm(p):
    order=np.argsort(p); out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out

def main():
    start=time.perf_counter()
    path=ROOT/"data/train.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"
    d=pd.read_csv(path,usecols=["id","price_mad","discount","seller_type","seller_id","price_firm"])
    raw=d.price_mad.to_numpy(float); p=np.where(raw<1000,raw*1000,raw)
    y=d.discount.to_numpy(float)
    assert np.all(p>0) and np.all((y>=0)&(y<=100))
    assert np.max(abs(y*10-np.rint(y*10)))<1e-8
    assert not np.any((y>0)&(y<.3))
    fold=np.zeros(len(d),int)
    for f,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1): fold[iv]=f
    category=np.where(y==0,"zero",np.where(y==.3,"atom03","tail"))
    amount=p*y/100; net=p-amount
    bands=pd.cut(p,[-np.inf,50000,100000,150000,250000,np.inf],
                 labels=["≤50k","50–100k","100–150k","150–250k",">250k"]).astype(str)
    freq=d.seller_id.map(d.seller_id.value_counts()).fillna(0).to_numpy()
    popmasks={"tous":np.ones(len(d),bool)}
    for name,values in (("prix",bands.to_numpy()),("vendeur",d.seller_type.fillna("absent").to_numpy()),
                        ("pli",fold),("statut",d.price_firm.to_numpy()),
                        ("frequence_vendeur",np.where(freq>=5,">=5",np.where(freq>=2,"2–4","1")))):
        for value in np.unique(values): popmasks[f"{name}:{value}"]=values==value
    observed=[]
    for cat in ("zero","atom03","tail"):
        ix=np.flatnonzero(category==cat)
        hh=hits(p[ix],y[ix])
        for j,name in enumerate(NAMES):
            observed.append(dict(category=cat,metric=name,n=len(ix),count=int(hh[j].sum()),
                                 share=float(hh[j].mean())))
    pd.DataFrame(observed).to_csv(OUT/"observations.csv",index=False,encoding="utf8")
    tail=np.flatnonzero(category=="tail")
    pt=p[tail]; yt=y[tail]; obs=hits(pt,yt).sum(1)
    subnames=list(popmasks)
    sub=np.array([popmasks[k][tail] for k in subnames],dtype=float)
    results=[]; stability=[]
    for width in (.20,.10,.40):
        # Les classes de prix sont ancrées à 100 000 MAD.
        group=pd.DataFrame(dict(b=np.floor(np.log(pt/100000)/width).astype(int),
            seller=d.seller_type.fillna("absent").to_numpy()[tail],
            firm=d.price_firm.to_numpy()[tail],fold=fold[tail]))
        groups=list(group.groupby(list(group.columns),sort=False).indices.values())
        movable=sum(len(ix) for ix in groups if len(ix)>1 and np.ptp(yt[ix])>0)
        rng=np.random.default_rng(840084)
        null=np.empty((999,16),float)
        subnull=np.empty((999,16,len(subnames)),float) if width==.20 else None
        for b in range(999):
            yp=yt.copy()
            for ix in groups:
                if len(ix)>1: yp[ix]=yt[rng.permutation(ix)]
            h=hits(pt,yp)
            null[b]=h.sum(1)
            if subnull is not None: subnull[b]=h.astype(float)@sub.T
        pv=(1+(null>=obs[None,:]-1e-8).sum(0))/1000
        adj=holm(pv) if width==.20 else np.full(16,np.nan)
        for j,name in enumerate(NAMES):
            results.append(dict(width=width,metric=name,n=len(tail),movable=movable,
                observed=int(obs[j]),null_mean=float(null[:,j].mean()),
                null_q025=float(np.quantile(null[:,j],.025)),null_q975=float(np.quantile(null[:,j],.975)),
                delta_pp=float(100*(obs[j]-null[:,j].mean())/len(tail)),p_upper=float(pv[j]),
                p_holm=float(adj[j]) if width==.20 else None))
        if subnull is not None:
            obsub=hits(pt,yt).astype(float)@sub.T
            for j,name in enumerate(NAMES):
                for k,pop in enumerate(subnames):
                    n=int(sub[k].sum())
                    if n:
                        stability.append(dict(metric=name,pop=pop,n=n,observed=int(obsub[j,k]),
                            null_mean=float(subnull[:,j,k].mean()),
                            delta_pp=float(100*(obsub[j,k]-subnull[:,j,k].mean())/n)))
    pd.DataFrame(results).to_csv(OUT/"permutations.csv",index=False,encoding="utf8")
    pd.DataFrame(stability).to_csv(OUT/"stabilite.csv",index=False,encoding="utf8")
    # Nombre de valeurs de Y au dixième restant possibles pour chaque P.
    ticks=np.arange(4,1001,dtype=float)/10
    pp=pt[:,None]; dd=pp*ticks[None,:]/100
    grid={}
    for label,v in (("D",dd),("Pnet",pp-dd)):
        for m in MULT:
            compatible=abs(v-m*np.rint(v/m))<=pp/2000+1e-7
            kept=compatible.mean(1)
            observed_ok=(distance(amount[tail] if label=="D" else net[tail])[
                list(MULT).index(m)]<=pt/2000+1e-7)
            grid[f"{label}:{int(m)}"]=dict(mean_fraction_ticks_kept=float(kept.mean()),
                median_fraction_ticks_kept=float(np.median(kept)),
                observed_coverage=float(observed_ok.mean()))
    exact_group=pd.DataFrame(dict(price=pt,seller=d.seller_type.to_numpy()[tail],
        firm=d.price_firm.to_numpy()[tail],fold=fold[tail])).groupby(
            ["price","seller","firm","fold"],dropna=False).indices
    exact_movable=sum(len(ix) for ix in exact_group.values() if len(ix)>1 and np.ptp(yt[ix])>0)
    report=dict(n=len(d),price_normalized=int((raw<1000).sum()),
        target_max_tenth_error=float(np.max(abs(y*10-np.rint(y*10)))),
        counts={k:int((category==k).sum()) for k in ("zero","atom03","tail")},
        price_multiple_counts={str(int(m)):int((abs(p-m*np.rint(p/m))<1e-7).sum()) for m in MULT},
        exact_price_movable=exact_movable,tail_grid=grid,
        seconds=time.perf_counter()-start)
    (OUT/"results.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=="__main__": main()
