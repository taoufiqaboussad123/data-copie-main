"""Descriptive checks of extraction and confounding; no model fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from research.campagne_p34.technical import extract, COH
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv'); t=extract(d)
with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['id'],d.id.to_numpy(dtype=str)); p=z['s9']; fold=z['fold']
err=d.discount.to_numpy(float)-p; ae=abs(err); flex=d.price_firm.eq(0).to_numpy()
rows=[]; adjusted={}
strata=pd.Series(list(zip(d.make,d.reg_year.le(2011),d.km.isna(),d.seller_type)))
for c in COH:
    for state in ('coherent','divergent','absent','ambiguous'):
        for segment,mask in [('all',np.ones(len(d),bool)),('flex',flex)]:
            m=t[c].eq(state).to_numpy()&mask
            rows.append(dict(field=c,state=state,segment=segment,n=int(m.sum()),
                mae=float(ae[m].mean()) if m.any() else None,
                median_residual=float(np.median(err[m])) if m.any() else None))
    eligible=t[c].isin(['coherent','divergent']).to_numpy()&flex
    bad=t[c].eq('divergent').to_numpy()
    def contrast(mask):
        vals=[]
        for _,ix in strata[mask].groupby(strata[mask]).groups.items():
            ix=np.asarray(ix); a=ix[bad[ix]]; b=ix[~bad[ix]]
            if min(len(a),len(b))<3: continue
            vals.append((len(a)*len(b)/(len(a)+len(b)),float(ae[a].mean()-ae[b].mean()),len(a)+len(b)))
        if not vals: return dict(strata=0,n=0,mae_difference=None)
        return dict(strata=len(vals),n=sum(x[2] for x in vals),
                    mae_difference=float(np.average([x[1] for x in vals],weights=[x[0] for x in vals])))
    adjusted[c]=dict(overlap=contrast(eligible),folds=[contrast(eligible&(fold==f)) for f in range(1,6)])
pd.DataFrame(rows).to_csv(OUT/'coverage.csv',index=False)
(OUT/'confounding.json').write_text(json.dumps(adjusted,indent=2),encoding='utf-8')
print(json.dumps(adjusted,indent=2))
