"""Descriptive error concentration and stability of fixed groups."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float)
with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['id'],d.id.to_numpy(dtype=str)); p=z['s9']; fold=z['fold']
err=y-p; ae=abs(err); tail=np.zeros(len(d),bool); tail[np.argsort(ae)[-250:]]=True
groups={'firm':d.price_firm.eq(1),'flex':d.price_firm.eq(0),'old':d.reg_year.le(2011),
    'km_missing':d.km.isna(),'version_missing':d.version.isna(),
    'old_flex_missing':d.reg_year.le(2011)&d.price_firm.eq(0)&d.km.isna(),
    'private':d.seller_type.eq('private'),'dealer':d.seller_type.eq('dealer')}
rows=[]
for k,m in groups.items():
    m=np.asarray(m,bool)
    rows.append(dict(group=k,n=int(m.sum()),mae=float(ae[m].mean()),
        share_total_absolute_error=float(ae[m].sum()/ae.sum()),tail_count=int((m&tail).sum()),
        tail_rate=float(tail[m].mean()),median_signed=float(np.median(err[m]))))
pd.DataFrame(rows).to_csv(OUT/'error_profiles.csv',index=False)
price=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
engine=d.engine_l.where(d.engine_l<=10,d.engine_l/1000)
v=price/engine; ref=v.groupby([d.make,d.model]).transform('median'); support=d.groupby(['make','model']).make.transform('size')
ratio=v/ref; rate=d.km/(2019-d.reg_year).clip(lower=1)
cells=[]
for old in (True,False):
 for high in (True,False):
  for intense in (True,False):
   m=(d.price_firm.eq(0)&(support>=10)&d.km.notna()&d.reg_year.le(2011).eq(old)&ratio.ge(1).eq(high)&rate.ge(15000).eq(intense)).to_numpy()
   cells.append(dict(old=old,ratio_high=high,km_rate_high=intense,n=int(m.sum()),
       fold_n=[int((m&(fold==f)).sum()) for f in range(1,6)],
       fold_median_residual=[float(np.median(err[m&(fold==f)])) if (m&(fold==f)).any() else None for f in range(1,6)]))
version=d.version.fillna('').str.lower()
hp=version.str.extract(r'(?<!\d)(\d{2,3})\s*(bhp|hp|ps)\b',expand=True)
result=dict(technical_cells_by_fold=cells,power_text_rows=int(hp[0].notna().sum()),
    power_units=hp[1].value_counts().to_dict(),tail_rows=250)
(OUT/'profiles.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
