"""Résumé des distributions P54 déjà calculées, sans entraînement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
with np.load(OUT/'oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
    p=z['p_local']; q=z['q_local']; c=z['q_city']; base=z['s11']; pred=z['p54']
y=d.discount.to_numpy(float)
m=d.price_firm.eq(0).to_numpy() & np.isfinite(p).all(1)
events=np.column_stack([y==0,y<=.3,y>=15]).astype(float)
out={'levels':[.1,.25,.5,.75,.9], 'mean_local_quantiles':q[m].mean(0).tolist(),
     'mean_city_quantiles':c[m].mean(0).tolist(),
     'median_local_median':float(np.median(q[m,2])),
     'raw_local_median_mae':float(abs(y[m]-q[m,2]).mean()),
     'raw_city_median_mae':float(abs(y[m]-c[m,2]).mean()),
     's11_mae':float(abs(y[m]-base[m]).mean()),'p54_mae':float(abs(y[m]-pred[m]).mean()),
     'mean_abs_change':float(abs(pred[m]-base[m]).mean()),'calibration':{}}
for k,name in enumerate(['zero','at_most_0.3','at_least_15']):
    bins=[]
    for lo,hi in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.000001]):
        v=m & (p[:,k]>=lo) & (p[:,k]<hi)
        if v.any(): bins.append(dict(lo=lo,hi=min(hi,1),n=int(v.sum()),
            predicted=float(p[v,k].mean()),observed=float(events[v,k].mean())))
    out['calibration'][name]=bins
(OUT/'distribution_detail.json').write_text(json.dumps(out,indent=2),encoding='utf8')
