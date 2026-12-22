"""Descriptive post-diagnostic comparison of archived P22 and S11, no fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv',usecols=['id','seller_id','price_firm','discount'])
with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
    s11=z['adaptive'].copy(); fold=z['fold'].copy()
shared=np.empty(len(d))
for j in range(1,6):
    with np.load(ROOT/f'research/campagne_p22/fold_{j}.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],np.flatnonzero(fold==j))
        shared[z['idx']]=z['shared']
mask=d.price_firm.eq(1).to_numpy(); a=d.loc[mask]
gain=abs(a.discount.to_numpy()-s11[mask])-abs(a.discount.to_numpy()-shared[mask])
codes,labels=pd.factorize(a.seller_id); n=len(labels)
sums=np.bincount(codes,weights=gain,minlength=n); counts=np.bincount(codes,minlength=n)
rng=np.random.default_rng(660001); draws=[]
for _ in range(100):
    ix=rng.integers(0,n,size=(50,n)); draws.extend(sums[ix].sum(1)/counts[ix].sum(1))
r=dict(scope='firm only, exploratory comparison of archived predictions',gain=float(gain.mean()),
    global_gain_if_replace_firm=float(gain.sum()/len(d)),
    fold_gain=[float(gain[fold[mask]==j].mean()) for j in range(1,6)],
    seller_ci95=np.quantile(draws,[.025,.975]).tolist())
(OUT/'comparaison_p22.json').write_text(json.dumps(r,indent=2),encoding='utf8')
print(json.dumps(r,indent=2))
