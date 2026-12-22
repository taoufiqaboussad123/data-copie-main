"""Descriptions hors pli de la complétude, sans nouveau modèle."""
import json
import numpy as np
import pandas as pd
from .run import ROOT, OUT, target, price_reference

d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
with np.load(OUT/'oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
    fold=z['fold'].copy(); base=z['s11'].copy(); p54=z['p54_segment'].copy()
t=target(d).to_numpy(); y=d.discount.to_numpy(float); r=y-base
fields=['version','color','service_history','fuel','body_type','seats','doors']
missing=d[fields].isna().sum(1).to_numpy()
gap=np.empty(len(d))
for j in range(1,6):
    q=np.flatnonzero(fold==j); gap[q]=price_reference(d.iloc[np.flatnonzero(fold!=j)],[d.iloc[q]])[0]
out={'groups':{},'price_gap_residual_spearman':{},'target_n':int(t.sum())}
for name,m in [('none',t&(missing==0)),('one',t&(missing==1)),('two',t&(missing==2)),
               ('three_or_more',t&(missing>=3)),('color_missing',t&d.color.isna().to_numpy()),
               ('color_present',t&d.color.notna().to_numpy())]:
    if not m.any(): continue
    out['groups'][name]={'n':int(m.sum()),'s11_mae':float(abs(r[m]).mean()),
        'median_residual':float(np.median(r[m])),'p54_gain':float((abs(r[m])-abs(y[m]-p54[m])).mean())}
out['price_gap_residual_spearman']={'all_target':float(pd.Series(gap[t]).corr(pd.Series(r[t]),method='spearman'))}
out['price_gap_residual_spearman']['folds']=[float(pd.Series(gap[t&(fold==j)]).corr(pd.Series(r[t&(fold==j)]),method='spearman')) for j in range(1,6)]
(OUT/'diagnostic.json').write_text(json.dumps(out,indent=2),encoding='utf8')
