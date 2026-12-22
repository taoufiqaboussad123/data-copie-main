from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
TRAIN=pd.read_csv(ROOT/'data/train.csv')
TEST=pd.read_csv(ROOT/'data/test.csv')
Y=TRAIN.discount.astype(float)

def summ(g):
 y=g.discount.astype(float)
 return pd.Series({'n':len(g),'mean':y.mean(),'median':y.median(),'p0':(y==0).mean(),'p03':(y==.3).mean(),'p15':(y==15).mean(),'unique':y.nunique()})

# Exact target support, integer-tenths lattice, atoms, gaps, and heaping.
v=Y.to_numpy(); uniq, counts=np.unique(np.round(v,1),return_counts=True)
delta=np.diff(uniq)
assert np.max(np.abs(v-np.round(v,1)))<1e-9
# Shape of the distribution by observable groups available at inference.
df=TRAIN.copy(); df['km_missing']=df.km.isna().map({True:'absent',False:'présent'})
df['age_bin']=pd.cut(2026-df.reg_year,[0,5,10,15,20,30,100],right=False,include_lowest=True).astype(str)
df['price_band']=pd.qcut(df.price_mad.rank(method='first'),4,labels=['Q1','Q2','Q3','Q4']).astype(str)
blocks={}
for name,col in [('firm','price_firm'),('seller_type','seller_type'),('km','km_missing'),('age','age_bin'),('price','price_band'),('city','city')]:
 t=df.groupby(col,dropna=False,observed=True).apply(summ,include_groups=False).reset_index()
 t.to_csv(OUT/f'dgp_by_{name}.csv',index=False,encoding='utf-8-sig')
 blocks[name]=t.to_dict(orient='records')
# Value clusters with at least 1% support among the non-atomic tail.
tail=pd.Series(v[v>.3]).value_counts().sort_index()
heaped=tail[tail>=20].rename_axis('discount').reset_index(name='count')
heaped.to_csv(OUT/'tail_value_concentrations.csv',index=False,encoding='utf-8-sig')
# train/test feature drift in selected target-relevant fields.
drift={}
for col in ['reg_year','km','price_mad','seller_n_ads','seller_since_months','lat','lon','n_photos','price_firm']:
 a=TRAIN[col]; b=TEST[col]
 drift[col]={'train_missing':float(a.isna().mean()),'test_missing':float(b.isna().mean()),'train_median':float(a.median()),'test_median':float(b.median())}
report={
 'n':len(v),'unique_values':int(len(uniq)),'min':float(v.min()),'max':float(v.max()),'mean':float(v.mean()),'median':float(np.median(v)),
 'exact_tenth_lattice':bool(np.max(np.abs(v-np.round(v,1)))<1e-9),'support_at_zero':int((v==0).sum()),'support_at_0_3':int((v==.3).sum()),
 'strictly_between_0_and_0_3':int(((v>0)&(v<.3)).sum()),'support_above_0_3':int((v>.3).sum()),
 'min_positive_gap':float(delta.min()),'gap_0_to_0_3_present':bool(np.any(np.isclose(uniq[:-1],0)&np.isclose(uniq[1:],.3))),
 'common_tail_values_n_ge_20':heaped.to_dict(orient='records'),'conditional_summaries':blocks,'train_test_marginal_drift':drift,
 'scope_note':'Descriptive evidence only. Concentrations do not identify a causal or synthetic data generator.'
}
(OUT/'dgp_diagnostics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:report[k] for k in ['n','unique_values','min','max','mean','median','exact_tenth_lattice','support_at_zero','support_at_0_3','strictly_between_0_and_0_3','support_above_0_3','min_positive_gap']},ensure_ascii=False))
