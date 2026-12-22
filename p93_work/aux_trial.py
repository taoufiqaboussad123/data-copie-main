import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables'))
import p92_advanced_spatial_hurdle as old
from trial import parametric, ordinal
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
D=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')

def aux_matrix(S,E,L,V,t,s):
    T=np.column_stack([t[k] for k in ['curve_anchor','curve_median','curve_slope','u_conditional','u_gp','trans_conditional','q_conditional','u_cond_median']])
    M=np.column_stack([s[k] for k in ['p0','low','dist','direct','tailq']])
    # Raw seller and vehicle metadata not included in P92, compact selection.
    R=V[:,[3,4,5,6,7,10,11,12,13,14,15,16,19]]
    return np.column_stack([S,E,L,T,M]),np.column_stack([S,E,L,T,M,R])

if __name__=='__main__':
    rows=[]
    for seed in old.SEEDS:
        for f in range(1,6):
            z=np.load(ROOT/f'p93_work/feature_{seed}_{f}.npz',allow_pickle=False)
            X,S,E,L,V,p,idx=(z[k] for k in ('X','S','E','L','V','p','idx'))
            t=np.load(ROOT/f'p93_work/transport_{seed}_{f}.npz',allow_pickle=False)
            s=np.load(ROOT/f'p93_work/specialist_{seed}_{f}.npz',allow_pickle=False)
            assert np.array_equal(t['idx'],idx) and np.array_equal(s['idx'],idx)
            A,B=aux_matrix(S,E,L,V,t,s)
            y=D.discount.to_numpy()[idx];g=D.seller_id.to_numpy()[idx]
            pred={}
            for a,b in GroupKFold(5).split(p,groups=g):
                for k,mat in [('aux_hgb',A),('aux_raw_hgb',B)]:
                    v=old.calibrate(mat[a],y[a],p[a],mat[b],p[b],ordinal=False)['distmix']
                    pred.setdefault(k,np.full(len(p),np.nan))[b]=v
                v=parametric(A[a],y[a],p[a],A[b],p[b])
                pred.setdefault('aux_param',np.full(len(p),np.nan))[b]=v
                v=ordinal(A[a],y[a],p[a],A[b],p[b])
                pred.setdefault('aux_ordinal',np.full(len(p),np.nan))[b]=v
            df=pd.read_csv(ROOT/f'p93_work/pred_{seed}_{f}.csv')
            assert np.array_equal(df.idx,idx)
            ref=df.P92.to_numpy()
            point=(df.P92+df.econ_hgb+df.compact_hgb+df.param+df.ordinal).to_numpy()/5
            pred['pointmix']=point
            pred['aux_ensemble']=np.mean([pred[k] for k in ['aux_hgb','aux_raw_hgb','aux_param','aux_ordinal']],axis=0)
            pred['aux_mix']=(point+pred['aux_ensemble'])/2
            pred['aux_hgbmix']=(point+pred['aux_hgb'])/2
            pred['aux_rawmix']=(point+pred['aux_raw_hgb'])/2
            pd.DataFrame(dict(idx=idx,**pred)).to_csv(ROOT/f'p93_work/aux_{seed}_{f}.csv',index=False)
            for k,v in pred.items():
                rows.append(dict(seed=seed,fold=f,model=k,mae=np.abs(y-v).mean(),gain=(np.abs(y-ref)-np.abs(y-v)).mean()))
            pd.DataFrame(rows).to_csv(ROOT/'p93_work/aux_results.csv',index=False)
            print(seed,f,[(k,round(np.abs(y-v).mean(),4)) for k,v in pred.items()],flush=True)
