"""Stabilité descriptive des écarts de prix par vendeur, sans apprentissage."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def main():
    p=ROOT/'data/train.csv'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=pd.read_csv(p,usecols=['id','seller_id','seller_type','price_firm'])
    with np.load(OUT/'features_oof.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        fold=z['fold'].copy(); gap=z['features'][:,0].copy()
    d['fold']=fold; d['gap']=gap
    d=d[d.seller_type.eq('dealer') & d.price_firm.eq(0)].copy()
    results=[]
    for pair in [(1,2),(2,3),(3,4),(4,5),(5,1)]:
        a=d[d.fold.isin(pair)].groupby('seller_id').gap.agg(['mean','median','size'])
        b=d[~d.fold.isin(pair)].groupby('seller_id').gap.agg(['mean','median','size'])
        t=a.join(b,lsuffix='_a',rsuffix='_b',how='inner')
        t=t[(t.size_a>=3)&(t.size_b>=3)]
        def stats(x,y):
            x=np.asarray(x); y=np.asarray(y)
            return dict(pearson=float(np.corrcoef(x,y)[0,1]),spearman=float(spearmanr(x,y).statistic),
                        median_abs_difference=float(np.median(abs(x-y))))
        results.append(dict(folds=list(pair),sellers=len(t),ads=int((t.size_a+t.size_b).sum()),
            mean=stats(t.mean_a,t.mean_b),median=stats(t.median_a,t.median_b),
            shrink_zero=stats(t.mean_a*t.size_a/(t.size_a+10),t.mean_b*t.size_b/(t.size_b+10))))
    means=d.groupby('seller_id').gap.transform('mean')
    total=float(((d.gap-d.gap.mean())**2).sum()); within=float(((d.gap-means)**2).sum())
    out=dict(split_results=results,n=len(d),sellers=int(d.seller_id.nunique()),
             between_variance_fraction=1-within/total,
             note='Comparaisons descriptives à poids égal par vendeur, au moins 3 annonces de chaque côté. Les cinq découpages se recouvrent. Références de marché hors vendeur et hors pli ; pas de cible dans les écarts.')
    (OUT/'stabilite.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__': main()
