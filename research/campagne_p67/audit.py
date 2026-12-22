"""Descriptive structural audit. No estimator, no target-derived features."""
from pathlib import Path
import json, hashlib, re
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
TECH=['fuel','gearbox','body_type','seats','doors']

def normalized(d):
    p=d.price_mad.to_numpy(float); e=d.engine_l.to_numpy(float)
    return np.where(p<1000,p*1000,p),np.where(e>10,e/1000,e)

def grid(x):
    x=np.asarray(x,float)
    return np.select([~np.isfinite(x),np.isclose(x%10000,0),np.isclose(x%1000,0),np.isclose(x%100,0)],
                     ['absent','10000','1000','100'],default='autre')

def mode_check(tr,va,keys,target,min_n=20):
    # Empirical cross-tabulation of covariates only, with fixed support/purity.
    a=tr[keys].fillna('__NA__').astype(str).agg('|'.join,axis=1)
    b=va[keys].fillna('__NA__').astype(str).agg('|'.join,axis=1)
    t=tr[target].fillna('__NA__').astype(str); q=va[target].fillna('__NA__').astype(str)
    tab=pd.crosstab(a.to_numpy(),t.to_numpy()); count=tab.sum(axis=1)
    mode=tab.idxmax(axis=1); purity=tab.max(axis=1)/count
    n=b.map(count).fillna(0).to_numpy(); pur=b.map(purity).fillna(0).to_numpy()
    m=b.map(mode).fillna('__UNKNOWN__').to_numpy()
    return np.select([(n<min_n)|(pur<.8),q.to_numpy()!=m],['support_faible','divergent'],default='conforme')

def seller_check(tr,va):
    cols=['seller_type','city','phone_verified']; g=tr.groupby('seller_id')
    n=va.seller_id.map(g.size()).fillna(0).to_numpy()
    conflict=np.zeros(len(va),bool)
    for col in cols:
        vals=g[col].agg(lambda s:set(s.astype(str)))
        conflict |= np.array([str(v) not in vals.get(k,set()) for k,v in zip(va.seller_id,va[col])])
    return np.select([n<2,conflict],['support_faible','divergent'],default='conforme')

def contrast(d,mask,eligible):
    # Compare raw target medians within fixed covariate strata.
    def calc(z):
        vals=[]; weights=[]
        for _,g in z.groupby(['price_firm','seller_type','old','km_missing'],observed=True):
            a=g.loc[g.flag,'discount']; b=g.loc[~g.flag,'discount']
            if min(len(a),len(b))>=5:
                vals.append(float(a.median()-b.median())); weights.append(min(len(a),len(b)))
        return (float(np.average(vals,weights=weights)) if weights else None,int(sum(weights)))
    z=d.loc[eligible].copy(); z['flag']=np.asarray(mask)[eligible]
    overall,n=calc(z); folds=[calc(g)[0] for _,g in z.groupby('fold')]
    return dict(n=int(len(z)),flag_n=int(z.flag.sum()),matched_weight=n,median_discount_contrast=overall,
        fold_contrasts=folds,positive_fold_count=sum(v is not None and v>0 for v in folds),
        negative_fold_count=sum(v is not None and v<0 for v in folds),
        groups={str(k):dict(n=len(g),median_discount=float(g.discount.median()),positive_rate=float(g.discount.gt(0).mean()))
                for k,g in z.groupby('flag')})

def main():
    read=lambda name:pd.read_csv(ROOT/f'data/{name}.csv',usecols=lambda c:c not in ('n_messages',) and (name=='train' or c!='discount'))
    d=read('train'); test=read('test'); assert len(d)==5000 and d.id.is_unique
    fold=np.empty(len(d),int)
    for j,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1): fold[iv]=j
    d['fold']=fold
    d['old']=d.reg_year.le(2011); d['km_missing']=d.km.isna()
    p,e=normalized(d); d['engine_bin']=np.rint(e*10).astype(int).astype(str)
    for col in ['fiscal_power','seats','doors']: d[col]=d[col].astype('string')
    price_grid=grid(p); km_grid=grid(d.km.to_numpy(float))
    checks={k:np.empty(len(d),object) for k in ['fiscal','body','seller']}
    for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(np.flatnonzero(fold==j),iv)
        tr,va=d.iloc[it],d.iloc[iv]
        checks['fiscal'][iv]=mode_check(tr,va,['engine_bin','fuel'],'fiscal_power')
        checks['body'][iv]=mode_check(tr,va,['body_type','doors'],'seats')
        checks['seller'][iv]=seller_check(tr,va)
    flags={'price_grid_1000':(np.isin(price_grid,['10000','1000']),np.ones(len(d),bool)),
           'km_grid_1000':(np.isin(km_grid,['10000','1000']),km_grid!='absent'),
           'fiscal_nonmodal':(checks['fiscal']=='divergent',checks['fiscal']!='support_faible'),
           'body_nonmodal':(checks['body']=='divergent',checks['body']!='support_faible'),
           'seller_conflict':(checks['seller']=='divergent',checks['seller']!='support_faible')}
    missing=d[TECH].isna().sum(axis=1).to_numpy()
    flags['partial_technical_missing']=(missing>0,missing<len(TECH))
    contrasts={k:contrast(d,a,b) for k,(a,b) in flags.items()}
    pd.DataFrame({k:v for k,v in checks.items()}).apply(pd.Series.value_counts).fillna(0).astype(int).to_csv(OUT/'coherence_counts.csv')
    for name,frame in [('train',d),('test',test)]:
        cols=[c for c in frame if c not in ['id','discount','fold','old','km_missing','engine_bin']]
        miss=frame[cols].isna().astype(int)
        patterns=miss.astype(str).agg(''.join,axis=1).value_counts()
        patterns.rename_axis('missing_bitmask').rename('n').to_csv(OUT/f'missing_patterns_{name}.csv')
    # All numeric grid counts and raw numeric lexical formats are target-free.
    grid_counts={}
    for name,frame in [('train',d),('test',test)]:
        pp,ee=normalized(frame)
        grid_counts[name]={col:pd.Series(grid(v)).value_counts().to_dict()
                           for col,v in [('price',pp),('km',frame.km),('engine_x100',ee*100)]}
    raw=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False,
                    usecols=['price_mad','km','engine_l','fiscal_power','reg_year'])
    lexical={c:raw[c].str.extract(r'\.(\d+)$',expand=False).str.len().fillna(0).astype(int).value_counts().sort_index().to_dict() for c in raw}
    hist=[]
    for col,v in [('log_price',np.log(p)),('km',d.km.to_numpy(float)),('engine_l',e)]:
        bins={'log_price':np.arange(8,15.01,.2),'km':np.arange(0,500001,10000),'engine_l':np.arange(0,10.01,.2)}[col]
        for seller,g in d.groupby('seller_type'):
            ix=g.index.to_numpy(); counts,edges=np.histogram(v[ix][np.isfinite(v[ix])],bins=bins)
            for lo,hi,n in zip(edges[:-1],edges[1:],counts): hist.append(dict(variable=col,seller_type=seller,lower=lo,upper=hi,n=int(n)))
    pd.DataFrame(hist).to_csv(OUT/'histograms.csv',index=False)
    result=dict(rows_train=len(d),rows_test=len(test),
        contrasts=contrasts,grid_counts=grid_counts,raw_decimal_digits=lexical,
        technical_missing_counts=pd.Series(missing).value_counts().sort_index().to_dict(),
        checks={k:pd.Series(v).value_counts().to_dict() for k,v in checks.items()},
        train_sha256=hashlib.sha256((ROOT/'data/train.csv').read_bytes()).hexdigest(),reserved_used=[])
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,default=int),encoding='utf8')
    print(json.dumps(result,indent=2,ensure_ascii=False,default=int))

if __name__=='__main__': main()
