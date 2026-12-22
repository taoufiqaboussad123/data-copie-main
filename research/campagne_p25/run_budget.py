"""Final predeclared budgeted P25: nested proxy selection and full outer S8."""
import time, json
from research.campagne_p25 import run as r
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import KFold
from kit.data import DATA
from kit.research_missingness_local_20261213 import HGB_PARAMS

def main():
    start=time.perf_counter(); r.DEADLINE=start+1050
    assert r.sha(DATA/'train.csv')==r.TRAIN_SHA
    if list(r.OUT.glob('fold_*.npz')) or (r.OUT/'run_info.json').exists():
        raise FileExistsError('P25 outputs exist')
    d=pd.read_csv(DATA/'train.csv'); y=d.discount.to_numpy(float)
    assert len(d)==5000 and d.id.is_unique
    records=[]; times=[]; curve=[]
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        r.check(); t0=time.perf_counter()
        with np.load(r.ROOT/f'research/campagne_p22/fold_{fold}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); ref=z['s8'].copy()
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        raw={c:[] for c in r.CONFIGS}; mats=[]
        for j,(ia,ib) in enumerate(KFold(2,shuffle=True,random_state=250000+fold).split(tr)):
            r.check(); ti=tr.iloc[ia].copy(); qi=tr.iloc[ib].copy(); qi['discount']=np.nan
            f=100+10*fold+j
            x,v=r.features(ti,qi,r.SEED+100*f,False,'A')
            truth=tr.discount.to_numpy(float)[ib]; yy=ti.discount.to_numpy(float)
            flex=np.flatnonzero(ti.price_firm.to_numpy()==0); firm=qi.price_firm.to_numpy()==1
            mats.append((x,v,yy,flex,firm,truth,f))
            for freq in sorted({c[2] for c in r.CONFIGS}):
                a,b=r.dense(x,v,freq)
                for cfg in (c for c in r.CONFIGS if c[2]==freq):
                    r.check(); leaves,minimum,_=cfg
                    m=HGB(**dict(HGB_PARAMS,max_iter=100,max_leaf_nodes=leaves,min_samples_leaf=minimum,
                                 random_state=r.SEED+f)).fit(a[flex],yy[flex])
                    p=np.maximum(0,m.predict(b)); p[firm]=0.
                    raw[cfg].extend(abs(truth-p).tolist())
        ranking=sorted(r.CONFIGS,key=lambda c:(np.mean(raw[c]),r.CONFIGS.index(c)))
        finalists=[r.CONFIGS[0]]+[c for c in ranking if c!=r.CONFIGS[0]][:2]
        losses={c:[] for c in finalists}
        for j,(x,v,yy,flex,firm,truth,f) in enumerate(mats):
            for freq in sorted({c[2] for c in finalists}):
                a,b=r.dense(x,v,freq)
                for cfg in (c for c in finalists if c[2]==freq):
                    r.check(); leaves,minimum,_=cfg
                    m=HGB(**dict(HGB_PARAMS,max_leaf_nodes=leaves,min_samples_leaf=minimum,
                                 random_state=r.SEED+f)).fit(a[flex],yy[flex])
                    p=np.maximum(0,m.predict(b)); p[firm]=0.
                    losses[cfg].extend(abs(truth-p).tolist())
                    if fold==1 and j==0 and cfg==r.CONFIGS[0]:
                        vf=~firm
                        for step,(pt,pv) in enumerate(zip(m.staged_predict(a[flex]),m.staged_predict(b)),1):
                            if step in (50,100,150,200,250,300):
                                curve.append(dict(iteration=step,train_mae=float(abs(yy[flex]-np.maximum(0,pt)).mean()),
                                  validation_mae=float(abs(truth[vf]-np.maximum(0,pv[vf])).mean())))
        chosen=min(finalists,key=lambda c:(np.mean(losses[c]),r.CONFIGS.index(c)))
        if chosen==r.CONFIGS[0]:
            pred=ref.copy()
        else:
            outer=r.make_bundles(tr,q,fold)
            pred,_=r.predict(outer,chosen); del outer
        blend=(ref+pred)/2
        assert np.isfinite(pred).all() and (pred>=0).all()
        np.savez_compressed(r.OUT/f'fold_{fold}.npz',idx=iv,s8=ref,optimized=pred,blend=blend)
        records.append(dict(fold=fold,chosen=chosen,finalists=finalists,
            screening_mae={str(c):float(np.mean(raw[c])) for c in r.CONFIGS},
            inner_mae={str(c):float(np.mean(losses[c])) for c in finalists}))
        times.append(time.perf_counter()-t0)
        (r.OUT/'progress.json').write_text(json.dumps(dict(records=records,fold_seconds=times,learning_curve=curve,
             elapsed_seconds=time.perf_counter()-start),indent=2),encoding='utf-8')
        print(f'fold {fold} completed {times[-1]:.1f}s total {time.perf_counter()-start:.1f}s',flush=True)
        del mats
    info=dict(seed=220319,inner_seed_rule='250000 + fold',configs=r.CONFIGS,records=records,
        fold_seconds=times,seconds=time.perf_counter()-start,learning_curve=curve,train_sha256=r.TRAIN_SHA,
        script_sha256=r.sha(r.OUT/'run_budget.py'),base_script_sha256=r.sha(r.OUT/'run.py'),
        protocol_sha256=r.sha(r.OUT/'PROTOCOLE.md'),reserved_seeds_used=[],ridge_alpha=1.5,
        prior_interrupted_seconds_upper_bound=1620,remaining_budget_at_start=1050,
        selection_proxy='S5-A main HGB, 2 inner folds, successive 100/300 iterations',
        parity_first_fold_previously_verified=3.55e-15,external_data=False,pretrained=False)
    (r.OUT/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
if __name__=='__main__': main()
