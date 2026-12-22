import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables/P93'))
from p93_run import arrays
from calibration import hgb_cdf,median
from sklearn.model_selection import GroupKFold
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
def run(j):
    seed,f=j
    d=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
    idx,p,X,S,E,L,V,t,s=arrays(ROOT/'artifacts',d,seed,f,ROOT/'p93_work')
    X=np.column_stack([S,E,L]);y=d.discount.to_numpy()[idx];g=d.seller_id.to_numpy()[idx]
    scores=[]
    for fold,(a,b) in enumerate(GroupKFold(5).split(p,groups=g)):
        rng=np.random.default_rng(94+fold+f)
        gg=rng.permutation(np.unique(g[a]))
        sizes=np.cumsum([np.sum(g[a]==i) for i in gg])
        for size in [200,400,600,800]:
            if size==800:it=a
            else:it=a[np.isin(g[a],gg[:np.searchsorted(sizes,size)+1])]
            v=median(hgb_cdf(X[it],y[it],p[it],X[b],p[b]))
            scores.append(dict(seed=seed,fold=f,subfold=fold,size=size,n=len(it),nval=len(b),mae=np.abs(y[b]-v).mean()))
    print(seed,f,flush=True)
    return scores
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as ex:r=list(ex.map(run,[(s,f) for s in [84471613,84471614] for f in range(1,6)]))
    a=pd.DataFrame([i for j in r for i in j]);a.to_csv(ROOT/'deliverables/P94/learning_curve.csv',index=False)
    print(a.groupby('size').apply(lambda t:np.average(t.mae,weights=t.nval),include_groups=False))
