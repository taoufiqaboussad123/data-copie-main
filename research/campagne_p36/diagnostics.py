"""Contrôles et descriptifs après OOF, sans ajustement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
with np.load(OUT/'oof_aligned.npz',allow_pickle=False) as z:
    a=dict(z)
assert np.array_equal(a['id'],d.id) and np.array_equal(a['y'],d.discount)
for j,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
    assert np.array_equal(iv,np.flatnonzero(a['fold']==j))
for mode in ('base','noM','full'):
    assert np.allclose(a['blend_'+mode],.5*a['s9']+.5*a[mode],atol=1e-12,rtol=0)
    assert np.array_equal(a[mode][d.price_firm.eq(1)],a['s9'][d.price_firm.eq(1)])
neg=d.price_firm.eq(0).to_numpy(); missing=d.km.isna().to_numpy()
priority=neg & missing & d.reg_year.le(2011).to_numpy()
y=a['y']; names=['s9','base','noM','full','blend_base','blend_noM','blend_full']
out=dict(priority_by_fold={},curves={},eco_support={},integrated={},complementarity={})
for j in range(1,6):
    m=priority&(a['fold']==j)
    out['priority_by_fold'][str(j)]=dict(n=int(m.sum()),mae={k:float(abs(y[m]-a[k][m]).mean()) for k in names})
for k in ('A','D'):
    out['eco_support'][k]={s:np.quantile(a[k][m],[.05,.25,.5,.75,.95]).tolist()
        for s,m in dict(known=neg&~missing,missing=neg&missing).items()}
for k in names:
    out['integrated'][k]={f'{l}-{h}':float(abs(np.clip(y,l,h)-np.clip(a[k],l,h)).mean())
        for l,h in [(.3,6),(10,20)]}
    out['complementarity'][k]=dict(residual_corr=float(np.corrcoef(
        (y-a[k])[neg],(y-a['s9'])[neg])[0,1]),
        mean_abs_prediction_difference=float(abs(a[k]-a['s9'])[neg].mean()))
c=pd.read_csv(OUT/'curves.csv')
for key,g in c[c.model.eq('full') & c.log_gap.round(3).isin([-.2,.2])].groupby(
        ['feature','km_missing','dealer','service','log_gap']):
    vals=g.effect_vs_zero.to_numpy()
    out['curves']['|'.join(map(str,key))]=dict(mean=float(vals.mean()),sd=float(vals.std(ddof=1)),
        minimum=float(vals.min()),maximum=float(vals.max()))
(OUT/'diagnostics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print('Contrôles OOF et diagnostics OK')
