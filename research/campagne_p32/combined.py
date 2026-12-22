"""Joint multiplicity correction across both P32 passes; no training."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float)
pred={}; fold=None
for prefix,path in [('implicit',OUT),('explicit',OUT/'explicit')]:
    with np.load(path/'oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        if fold is None: fold=z['fold'].copy(); pred['s9']=z['s9'].copy()
        else: assert np.array_equal(fold,z['fold']) and np.array_equal(pred['s9'],z['s9'])
        for k in z.files:
            if k not in ('idx','id','fold','rare','s9'): pred[prefix+'_'+k]=z[k].copy()
names=list(pred)[1:]; loss={k:abs(y-p) for k,p in pred.items()}
g=np.column_stack([loss['s9']-loss[k] for k in names])
code,levels=pd.factorize(d.seller_id.astype(str)); n=len(levels)
counts=np.bincount(code,minlength=n)
sums=np.column_stack([np.bincount(code,weights=g[:,j],minlength=n) for j in range(len(names))])
rng=np.random.default_rng(320320); boot=np.empty((5000,len(names)))
for i in range(0,5000,50):
    ix=rng.integers(0,n,size=(50,n)); boot[i:i+50]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
crit=norm.ppf(1-.05/(2*len(names))); se=boot.std(0,ddof=1)
result={}
for j,k in enumerate(names):
    mu=float(g[:,j].mean()); fg=[float(g[fold==f,j].mean()) for f in range(1,6)]
    ci=[mu-crit*float(se[j]),mu+crit*float(se[j])]; fav=sum(x>1e-10 for x in fg)
    result[k]=dict(mae=float(loss[k].mean()),gain=mu,fold_gains=fg,favorable_folds=fav,
        corrected_ci=ci,selected=bool(mu>=.03 and fav>=4 and ci[0]>0))
out=dict(s9_mae=float(loss['s9'].mean()),contrasts=result,bootstrap=dict(draws=5000,seed=320320,
    clusters=n,contrasts=len(names),critical=float(crit),method='paired seller cluster bootstrap SE, normal Bonferroni'))
(OUT/'combined_results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('Contrastes',len(names),'sélectionnés',[k for k,v in result.items() if v['selected']])
