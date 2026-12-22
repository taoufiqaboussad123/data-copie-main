import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables'))
import p92_advanced_spatial_hurdle as old
from cdf_trial import hgb_cdf,param_cdf,ordinal_cdf,median
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
D=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
def weighted_cdf(X,S,E,L,p,y,a,b):
    Z=np.column_stack([X,E,L]);A=np.column_stack([S,E,L])
    fs=[hgb_cdf(X[a],y[a],p[a],X[b],p[b]),hgb_cdf(Z[a],y[a],p[a],Z[b],p[b]),
        hgb_cdf(A[a],y[a],p[a],A[b],p[b]),param_cdf(A[a],y[a],p[a],A[b],p[b]),
        ordinal_cdf(A[a],y[a],p[a],A[b],p[b])]
    return (fs[0]+fs[1]+2*fs[2]+2*fs[3]+fs[4])/7
if __name__=='__main__':
    rows=[]
    for seed in old.SEEDS:
        for f in range(1,6):
            z=np.load(ROOT/f'p93_work/feature_{seed}_{f}.npz',allow_pickle=False)
            X,S,E,L,p,idx=(z[k] for k in ('X','S','E','L','p','idx'))
            y=D.discount.to_numpy()[idx];g=D.seller_id.to_numpy()[idx]
            pred=np.full(len(p),np.nan)
            for a,b in GroupKFold(10).split(p,groups=g):
                pred[b]=median(weighted_cdf(X,S,E,L,p,y,a,b))
            cdf=pd.read_csv(ROOT/f'p93_work/cdf_{seed}_{f}.csv');base=pd.read_csv(ROOT/f'p93_work/pred_{seed}_{f}.csv')
            assert np.array_equal(cdf.idx,idx) and np.array_equal(base.idx,idx)
            ref=base.P92.to_numpy();p5=cdf.cdf_weighted.to_numpy()
            ans={'cdf5':p5,'cdf10':pred,'bag510':.5*(pred+p5)}
            pd.DataFrame(dict(idx=idx,**ans)).to_csv(ROOT/f'p93_work/bag_{seed}_{f}.csv',index=False)
            for k,v in ans.items():
                rows.append(dict(seed=seed,fold=f,model=k,mae=np.abs(y-v).mean(),gain=(np.abs(y-ref)-np.abs(y-v)).mean()))
            pd.DataFrame(rows).to_csv(ROOT/'p93_work/bag_results.csv',index=False)
            print(seed,f,[(k,round(np.abs(y-v).mean(),4)) for k,v in ans.items()],flush=True)
