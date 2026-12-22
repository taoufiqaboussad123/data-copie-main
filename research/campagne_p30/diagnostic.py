"""H3 descriptive diagnostics, restricted to outer fold 1's training set."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
EDGES=np.array([0., .3, 3., 6., 10., 15., 22.])
def classes(y): return np.searchsorted(EDGES, np.asarray(y), side='left')
def price(s): return np.where(s>=1000, s, s*1000).astype(float)

def main():
    path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=pd.read_csv(path,usecols=['discount','price_mad','price_firm','km','make','model','reg_year'])
    it,iv=next(KFold(5,shuffle=True,random_state=220319).split(d))
    d=d.iloc[it].copy(); d=d[d.price_firm.eq(0)].copy()
    p=price(d.price_mad.to_numpy()); y=d.discount.to_numpy(float)
    assert np.isfinite(p).all() and (p>0).all() and (y>=0).all()
    d['k']=classes(y); d['u']=np.log(p); d['missing']=d.km.isna()
    rows=[]
    for (k,m),g in d.groupby(['k','missing'],observed=True):
        rows.append(dict(k=int(k),missing=bool(m),n=len(g),mean_logprice=float(g.u.mean()),
            sd_logprice=float(g.u.std()),quantiles=np.quantile(g.u,[.05,.25,.5,.75,.95]).tolist()))
    d['cohort']=pd.cut(d.reg_year,[0,2005,2011,2015,2020,np.inf])
    d['stratum']=d['make'].astype(str)+'|'+d['model'].astype(str)+'|'+d.cohort.astype(str)
    counts=d.groupby(['stratum','missing'],observed=True).u.transform('size')
    keep=counts>=5; sub=d[keep].copy()
    sub['du']=sub.u-sub.groupby(['stratum','missing'],observed=True).u.transform('mean')
    sub['dk']=sub.k-sub.groupby(['stratum','missing'],observed=True).k.transform('mean')
    result=dict(outer_seed=220319,outer_fold=1,training_rows=len(it),negotiable_rows=len(d),
        external_rows_used=0,price_normalized=int((d.price_mad<1000).sum()),
        class_counts=np.bincount(d.k,minlength=8).tolist(),missing_km=int(d.missing.sum()),
        raw_spearman=float(d[['k','u']].corr(method='spearman').iloc[0,1]),
        within_stratum_rows=len(sub),within_stratum_pearson=float(sub[['dk','du']].corr().iloc[0,1]),
        by_class_and_missing=rows,
        caveat='Descriptif interne, association non causale. Les strates de taille >= 5 restent hétérogènes.')
    (OUT/'diagnostic.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='by_class_and_missing'},indent=2))
if __name__=='__main__': main()
