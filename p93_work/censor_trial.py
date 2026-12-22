import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'deliverables'))
import p92_advanced_spatial_hurdle as old
from aux_trial import aux_matrix
from cdf_trial import hgb_cdf,median
from trial import parametric,ordinal
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
D=pd.read_csv(ROOT/'artifacts/data/train.csv',usecols=lambda c:c!='n_messages')
if __name__=='__main__':
    rows=[]
    for seed in old.SEEDS:
        for f in range(1,6):
            z=np.load(ROOT/f'p93_work/feature_{seed}_{f}.npz',allow_pickle=False)
            X,S,E,L,V,p,idx=(z[k] for k in ('X','S','E','L','V','p','idx'))
            t=np.load(ROOT/f'p93_work/transport_{seed}_{f}.npz',allow_pickle=False);s=np.load(ROOT/f'p93_work/specialist_{seed}_{f}.npz',allow_pickle=False)
            path=ROOT/f'p93_work/censored_{seed}_{f}.npz'
            while not path.exists():time.sleep(1)
            c=np.load(path,allow_pickle=False)
            assert np.array_equal(c['idx'],idx)
            C=np.column_stack([c[k] for k in ['censor_field','censor_atom','censor_mu','censor_sd','censor_median','censor_q25']])
            A,B=aux_matrix(S,E,L,V,t,s)
            compact=np.column_stack([S,E,L,C]);full=np.column_stack([B,C])
            y=D.discount.to_numpy()[idx];g=D.seller_id.to_numpy()[idx]
            pred={}
            for a,b in GroupKFold(5).split(p,groups=g):
                for k,mat in [('censor_compact',compact),('censor_full',full)]:
                    v=old.calibrate(mat[a],y[a],p[a],mat[b],p[b],ordinal=False)['distmix']
                    pred.setdefault(k,np.full(len(p),np.nan))[b]=v
                F=hgb_cdf(compact[a],y[a],p[a],compact[b],p[b])
                F2=hgb_cdf(full[a],y[a],p[a],full[b],p[b])
                v=median(.5*(F+F2))
                pred.setdefault('censor_cdf',np.full(len(p),np.nan))[b]=v
            df=pd.read_csv(ROOT/f'p93_work/pred_{seed}_{f}.csv');ref=df.P92.to_numpy();cdf=pd.read_csv(ROOT/f'p93_work/cdf_{seed}_{f}.csv')
            aux=pd.read_csv(ROOT/f'p93_work/aux_{seed}_{f}.csv')
            assert np.array_equal(df.idx,idx) and np.array_equal(cdf.idx,idx) and np.array_equal(aux.idx,idx)
            cdfref=cdf.cdf_weighted.to_numpy()
            pred['cdf_ref']=cdfref
            pred['censor_mix']=(cdfref+pred['censor_compact']+pred['censor_full']+pred['censor_cdf'])/4
            pred['censor_auxmix']=(2*cdfref+aux.aux_raw_hgb.to_numpy()+pred['censor_full']+pred['censor_compact'])/5
            pred['censor_half']=(cdfref+.5*(pred['censor_compact']+pred['censor_full']))/2
            pred['auxcdf']=(cdfref+aux.aux_raw_hgb.to_numpy())/2
            pd.DataFrame(dict(idx=idx,**pred)).to_csv(ROOT/f'p93_work/censor_pred_{seed}_{f}.csv',index=False)
            for k,v in pred.items():
                rows.append(dict(seed=seed,fold=f,model=k,mae=np.abs(y-v).mean(),gain=(np.abs(y-ref)-np.abs(y-v)).mean()))
            pd.DataFrame(rows).to_csv(ROOT/'p93_work/censor_trial_results.csv',index=False)
            print(seed,f,[(k,round(np.abs(y-v).mean(),4)) for k,v in pred.items()],flush=True)
