"""Assemblage aligné des probabilités P57 déjà calculées."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv',usecols=['id'])
out={'id':d.id.to_numpy(dtype=str)}
for protocol in ('random','group'):
    fold=np.zeros(len(d),int); base=np.full(len(d),np.nan); sign=np.full(len(d),-1,int)
    prob={k:np.full((len(d),3),np.nan) for k in ('logistic','gbm')}
    for j in range(1,6):
        p=OUT/f'{protocol}_{j}.npz'
        if not p.exists(): continue
        with np.load(p,allow_pickle=False) as z:
            ix=z['idx']; assert not fold[ix].any(); fold[ix]=j; base[ix]=z['base']; sign[ix]=z['sign']
            for k in prob:
                a=z[k]; assert np.allclose(a.sum(1),1) and (a>=0).all(); prob[k][ix]=a
    out[protocol+'_fold']=fold; out[protocol+'_base']=base; out[protocol+'_sign']=sign
    for k,v in prob.items(): out[protocol+'_'+k]=v
np.savez_compressed(OUT/'oof_aligned.npz',**out)
