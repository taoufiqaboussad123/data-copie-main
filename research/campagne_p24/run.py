"""P24 nested loss/encoding ablation. No submissions or Git operations."""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4' if k=='OMP_NUM_THREADS' else '1'
from pathlib import Path
import hashlib, json, sys, time
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold
from kit.research_missingness_local_20261213 import prep_dense
from research.campagne_01 import validation as val
from research.campagne_p20 import run_p20a as pa
from research.campagne_p24.loss import objective
from research.campagne_p24.check_loss import check
from research.campagne_p24 import encoding

OUT=Path(__file__).resolve().parent
NAMES=('l1_onehot','smooth05_onehot','smooth2_onehot','l1_te','smooth05_te','smooth2_te')
DELTA={'l1':None,'smooth05':.5,'smooth2':2.}
PRIORITY='smooth2_te'
TRAIN_SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
PARAMS=dict(n_estimators=250,learning_rate=.04,min_child_samples=25,reg_lambda=3,
            subsample=.85,subsample_freq=1,colsample_bytree=.9,max_delta_step=2.,
            n_jobs=4,verbosity=-1,force_col_wise=True)
LIMIT=1800

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check_time(deadline):
    if time.perf_counter()>deadline: raise TimeoutError('P24 budget exhausted')

def matrices(tr,q,seed,inside,enc_seed):
    q=q.copy(deep=True); q['discount']=np.nan
    x,b=val.features(tr,q,'deux',seed,False,inside)
    (a,c,g),(aq,cq,gq),err=pa.ridge_components(tr,q,seed+37,3 if inside else 5)
    x=pa.attach(x,a,c,g,'S5_A_plus_B'); b=pa.attach(b,aq,cq,gq,'S5_A_plus_B')
    flex=np.flatnonzero(tr.price_firm.to_numpy()==0)
    base_a,base_b=prep_dense(x.iloc[flex],b)
    ta,tb=encoding.crossfit(tr.iloc[flex],q,tr.discount.to_numpy(float)[flex],enc_seed)
    return {'onehot':(base_a,base_b),'te':(np.column_stack([base_a,ta]),np.column_stack([base_b,tb]))},flex,err

def fit_predict(a,b,y,loss,leaves,seed,deadline):
    check_time(deadline); delta=DELTA[loss]; initial=float(np.median(y))
    obj='regression_l1' if delta is None else objective(delta)
    model=LGBMRegressor(**PARAMS,objective=obj,num_leaves=leaves,random_state=seed,
                        bagging_seed=seed,feature_fraction_seed=seed)
    def limit_callback(env): check_time(deadline)
    model.fit(a,y,init_score=np.full(len(y),initial),callbacks=[limit_callback])
    return np.maximum(0,initial+model.predict(b))

def split_name(name):
    loss,enc=name.rsplit('_',1); return loss,enc

def outer(tr,q,fold,deadline):
    y=tr.discount.to_numpy(float); firm=q.price_firm.eq(1).to_numpy()
    scores={k:{7:0.,15:0.} for k in NAMES}; nval=0
    # Only inner held-out targets determine leaf count. Every auxiliary is rebuilt.
    for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=240319+fold).split(tr)):
        check_time(deadline); ti=tr.iloc[ia].copy(); qi=tr.iloc[ib].copy(); truth=qi.discount.to_numpy(float).copy(); qi['discount']=np.nan
        mats,flex,_=matrices(ti,qi,170319+10000*fold+j,True,250319+100*fold+j)
        qflex=qi.price_firm.eq(0).to_numpy(); nval+=len(qi)
        for name in NAMES:
            loss,enc=split_name(name); a,b=mats[enc]
            for leaves in (7,15):
                p=fit_predict(a,b,ti.discount.to_numpy(float)[flex],loss,leaves,170319+100*fold+j,deadline)
                p[~qflex]=0.; scores[name][leaves]+=float(abs(truth-p).sum())
    leaves={k:min((7,15),key=lambda l:(scores[k][l],l)) for k in NAMES}
    mats,flex,identity=matrices(tr,q,170319+100*fold,False,250319+100*fold)
    pred={}
    for name in NAMES:
        loss,enc=split_name(name); a,b=mats[enc]
        p=fit_predict(a,b,y[flex],loss,leaves[name],170319+fold,deadline); p[firm]=0.; pred[name]=p
    loss,enc=split_name(PRIORITY); a,b=mats[enc]
    repeat=fit_predict(a,b,y[flex],loss,leaves[PRIORITY],170319+fold+1000003,deadline); repeat[firm]=0.
    return pred,repeat,leaves,{k:{str(l):v/nval for l,v in scores[k].items()} for k in NAMES},identity

def main():
    start=time.perf_counter(); deadline=start+LIMIT
    check()  # derivative verification must pass before any model fit
    path=ROOT/'data/train.csv'; assert sha(path)==TRAIN_SHA
    if list(OUT.glob('fold_*.npz')) or (OUT/'run_info.json').exists(): raise FileExistsError('Preserve existing P24 outputs')
    d=pd.read_csv(path); assert len(d)==5000 and d.id.is_unique
    times=[]; choices=[]; sources={}
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        check_time(deadline); t0=time.perf_counter()
        p22=ROOT/f'research/campagne_p22/fold_{fold}.npz'; p23=ROOT/f'research/campagne_p23/fold_{fold}.npz'
        sources[str(p22.relative_to(ROOT)).replace('\\','/')]=sha(p22)
        with np.load(p22,allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); s8=z['s8'].copy(); p22blend=z['blend'].copy(); p22shared=z['shared'].copy()
        with np.load(p23,allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv) and np.array_equal(z['s8'],s8)
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        pred,repeat,leaves,inner,identity=outer(tr,q,fold,deadline)
        blend=(s8+pred[PRIORITY])/2
        np.savez_compressed(OUT/f'fold_{fold}.npz',idx=iv,s8=s8,p22blend=p22blend,p22shared=p22shared,
                            blend=blend,repeat=repeat,**pred)
        times.append(time.perf_counter()-t0); choices.append({'fold':fold,'leaves':leaves,'inner_mae':inner,'ridge_identity':identity})
        print('fold',fold,'seconds',round(times[-1],1),'priority_mae',round(float(abs(d.discount.to_numpy(float)[iv]-pred[PRIORITY]).mean()),5),flush=True)
    info={'outer_seed':220319,'train_sha256':TRAIN_SHA,'p22_sha256':sources,'params':PARAMS,
          'priority':PRIORITY,'choices':choices,'fold_seconds':times,'seconds':time.perf_counter()-start,
          'script_sha256':sha(Path(__file__)),'encoding_sha256':sha(OUT/'encoding.py'),
          'loss_sha256':sha(OUT/'loss.py'),'protocol_sha256':sha(OUT/'PROTOCOLE.md'),'reserved_seeds_used':[]}
    (OUT/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')

if __name__=='__main__': main()
