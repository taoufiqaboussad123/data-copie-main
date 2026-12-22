"""Additional descriptive diagnostics on the saved pilot, no fits."""
from models import limit_cpu, beta_parts
limit_cpu()
from scipy.special import betainc
from pathlib import Path
import numpy as np
import pandas as pd
import json

root=Path(__file__).resolve().parents[2]
run=root/'research/campagne_p70/run2'
d=pd.read_csv(root/'data/train.csv',usecols=['discount','km','seller_type'])
with np.load(run/'fold_1.npz',allow_pickle=False) as z:
    a={k:z[k].copy() for k in z.files}
q=d.iloc[a['idx']].reset_index(drop=True).loc[a['flex']]
y=q.discount.to_numpy()
prob=a['ordinal']; cum=np.cumsum(prob,axis=1)
wr=a['rowweights']; b=np.arange(1,5)
cc=(wr[:,None,:]*betainc(b,5-b,cum[:,:,None])).sum(2)
p=np.diff(np.column_stack([np.zeros(len(y)),cc]),axis=1)
u=(a['price_lo']+a['price_hi'])/2
quart=np.minimum((u*4).astype(int),3)
def metrics(m):
    if not m.any(): return None
    return dict(n=int(m.sum()),zero_pred=float(p[m,0].mean()),
        zero_obs=float((y[m]==0).mean()),atom03_pred=float(p[m,1].mean()),
        atom03_obs=float((y[m]==.3).mean()))
out=dict(price_rank_quartiles={str(i+1):metrics(quart==i) for i in range(4)},
    by_km={str(v):metrics(q.km.isna().to_numpy()==v) for v in [False,True]},
    signed_error={k:float((a[k]-d.iloc[a['idx']].discount.to_numpy()).mean())
                  for k in ['s11','B0','B1','B2']})
(run/'diagnostics.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps(out,indent=2))
