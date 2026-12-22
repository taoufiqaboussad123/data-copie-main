"""Budget-reduced nested capacity search, using S5-A as selection proxy."""
import time, json
from research.campagne_p25 import run as r
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import KFold
from kit.data import DATA
from kit.research_missingness_local_20261213 import HGB_PARAMS

def screen(b,truth,curve=False):
    out={}; trace=None
    for freq in sorted({c[2] for c in r.CONFIGS}):
        r.check()
        a,v=r.dense(b['x'],b['v'],freq)
        for cfg in (c for c in r.CONFIGS if c[2]==freq):
            r.check()
            leaves,minimum,_=cfg; f=b['fold']; ix=b['flex']
            m=HGB(**dict(HGB_PARAMS,max_leaf_nodes=leaves,min_samples_leaf=minimum,
                         random_state=r.SEED+f)).fit(a[ix],b['y'][ix])
            p=np.maximum(0,m.predict(v)); p[b['firm']]=0.
            out[cfg]=abs(truth-p)
            if curve and cfg==r.CONFIGS[0]:
                vf=~b['firm']; tp=m.staged_predict(a[ix]); vp=m.staged_predict(v); trace=[]
                for step,(t,h) in enumerate(zip(tp,vp),1):
                    if step in (50,100,150,200,250,300):
                        trace.append(dict(iteration=step,train_mae=float(abs(b['y'][ix]-np.maximum(0,t)).mean()),
                            validation_mae=float(abs(truth[vf]-np.maximum(0,h[vf])).mean())))
    return out,trace

def main():
    start=time.perf_counter(); r.DEADLINE=start+1350
    assert r.sha(DATA/'train.csv')==r.TRAIN_SHA
    if list(r.OUT.glob('fold_*.npz')) or (r.OUT/'run_info.json').exists():
        raise FileExistsError('Preserve existing P25 results')
    d=pd.read_csv(DATA/'train.csv'); y=d.discount.to_numpy(float)
    assert len(d)==5000 and d.id.is_unique
    records=[]; times=[]; trace=None
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        r.check(); t0=time.perf_counter()
        with np.load(r.ROOT/f'research/campagne_p22/fold_{fold}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); ref=z['s8'].copy()
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        outer=r.make_bundles(tr,q,fold)
        base,_=r.predict(outer,r.CONFIGS[0]); parity=float(abs(base-ref).max())
        if parity>1e-9: raise AssertionError(f'S8 parity {fold}: {parity}')
        inner=[]; raw={c:[] for c in r.CONFIGS}
        for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=250000+fold).split(tr)):
            r.check(); ti=tr.iloc[ia].copy(); qi=tr.iloc[ib].copy(); qi['discount']=np.nan
            b=r.bundle(ti,qi,100+10*fold+j,'A')
            truth=tr.discount.to_numpy(float)[ib]
            losses,curve=screen(b,truth,fold==1 and j==0)
            if curve is not None: trace=curve
            for c in r.CONFIGS: raw[c].extend(losses[c].tolist())
            inner.append((b,truth))
            print(f'fold {fold} internal {j+1} screened',flush=True)
        rank=sorted(r.CONFIGS,key=lambda c:(np.mean(raw[c]),r.CONFIGS.index(c)))
        finalists=[r.CONFIGS[0]]+[c for c in rank if c!=r.CONFIGS[0]][:2]
        final={c:[] for c in finalists}
        for b,truth in inner:
            pp,_=r.evaluate([b],finalists)
            for c in finalists: final[c].extend(abs(truth-pp[c]).tolist())
        chosen=min(finalists,key=lambda c:(np.mean(final[c]),r.CONFIGS.index(c)))
        pred,_=r.predict(outer,chosen); blend=(ref+pred)/2
        assert np.isfinite(pred).all() and (pred>=0).all()
        np.savez_compressed(r.OUT/f'fold_{fold}.npz',idx=iv,s8=ref,optimized=pred,blend=blend)
        records.append(dict(fold=fold,chosen=chosen,finalists=finalists,parity_max=parity,
            screening_mae={str(c):float(np.mean(raw[c])) for c in r.CONFIGS},
            corrected_mae={str(c):float(np.mean(final[c])) for c in finalists}))
        times.append(time.perf_counter()-t0)
        (r.OUT/'progress.json').write_text(json.dumps(dict(records=records,fold_seconds=times,
            learning_curve=trace,elapsed_seconds=time.perf_counter()-start),indent=2),encoding='utf-8')
        print(f'fold {fold} complete {times[-1]:.1f}s, total {time.perf_counter()-start:.1f}s',flush=True)
        del outer,inner
    info=dict(seed=220319,inner_seed_rule='250000 + fold',configs=r.CONFIGS,records=records,
       fold_seconds=times,seconds=time.perf_counter()-start,learning_curve=trace,
       train_sha256=r.TRAIN_SHA,script_sha256=r.sha(r.OUT/'run_reduced.py'),
       base_script_sha256=r.sha(r.OUT/'run.py'),protocol_sha256=r.sha(r.OUT/'PROTOCOLE.md'),
       reserved_seeds_used=[],ridge_alpha=1.5,external_data=False,pretrained=False,
       prior_interrupted_seconds_upper_bound=1290,remaining_budget_at_start=1350,
       selection_proxy='A: base screening then corrected finalists')
    (r.OUT/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
if __name__=='__main__': main()
