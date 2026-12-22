"""Read completed P64 predictions; no training."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
OFFSETS=[0,2000006,3000009,4000012]

def main():
    d=pd.read_csv(ROOT/'data/train.csv',usecols=['id','seller_id','discount','price_firm','km'])
    ps=[]; idx=None
    for delta in OFFSETS:
        with np.load(OUT/f'seed_{delta}.npz',allow_pickle=False) as z:
            if idx is None: idx=z['idx'].copy()
            assert np.array_equal(idx,z['idx'])
            ps.append(z['pred'].copy())
    p=np.column_stack(ps); y=d.discount.to_numpy(float)[idx]
    names=['S11','seed_1','seed_2','seed_3','mean','median']
    p=np.column_stack([p,p[:,1:].mean(axis=1),np.median(p[:,1:],axis=1)])
    assert np.isfinite(p).all()
    err=y[:,None]-p; loss=abs(err); gain=loss[:,[0]]-loss
    codes,labels=pd.factorize(d.seller_id.iloc[idx].astype(str)); n=len(labels)
    counts=np.bincount(codes,minlength=n)
    sums=np.column_stack([np.bincount(codes,weights=gain[:,j],minlength=n) for j in range(len(names))])
    rng=np.random.default_rng(640001); draws=[]
    for _ in range(100):
        ix=rng.integers(0,n,size=(50,n))
        draws.append(sums[ix].sum(axis=1)/counts[ix].sum(axis=1)[:,None])
    ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
    dist=np.array([[abs(p[:,i]-p[:,j]).mean() for j in range(len(names))] for i in range(len(names))])
    result={'scope':'one development fold, seed 220319, fold 1','rows':len(idx),'sellers':n,
        'mae':dict(zip(names,loss.mean(axis=0).tolist())),
        'gain_vs_s11':dict(zip(names,gain.mean(axis=0).tolist())),
        'seller_ci95':{k:ci[:,j].tolist() for j,k in enumerate(names)},
        'residual_correlation':{'names':names,'matrix':np.corrcoef(err.T).tolist()},
        'mean_absolute_prediction_difference':{'names':names,'matrix':dist.tolist()},
        'mean_prediction_sd_three':float(p[:,1:4].std(axis=1).mean()),
        'reserved_seeds_used':[],'bootstrap_draws':5000}
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ('mae','gain_vs_s11','seller_ci95')},indent=2))

if __name__=='__main__': main()
