"""Internal pilot or frozen outer evaluation; no uploads or Git operations."""
from common import *
from sklearn.model_selection import KFold
import sys
import time

def pilot():
    path=OUT/'pilot.json'
    if path.exists(): raise FileExistsError(path)
    start=time.perf_counter(); deadline=start+420
    d=load(); it,iv=next(KFold(5,shuffle=True,random_state=220319).split(d))
    ia,ib=next(KFold(5,shuffle=True,random_state=300001).split(it))
    assert not set(it[ia]) & set(iv) and not set(it[ib]) & set(iv)
    tr=d.iloc[it[ia]].copy(); va=d.iloc[it[ib]].copy()
    tr=tr[tr.price_firm.eq(0)]; va=va[va.price_firm.eq(0)]
    model=Pipeline().fit(tr,deadline)
    pred,prob,aux=model.predict(va.drop(columns='discount'))
    k=classes(va.discount.to_numpy(float)); n=len(k)
    nll=float(-np.log(np.maximum(prob['inv'][np.arange(n),k],1e-300)).mean())
    elapsed=time.perf_counter()-start
    result=dict(seconds=elapsed,train=len(tr),validation=n,external_rows_used=0,
        internal_seed=300001,models=model.info,internal_class_logloss=nll,
        normalization_max=float(max(abs(p.sum(axis=1)-1).max() for p in prob.values())),
        estimated_full_seconds_with_margin=1.2*5*1.6*elapsed)
    result['estimated_total_seconds']=elapsed+result['estimated_full_seconds_with_margin']+30
    result['go']=result['estimated_total_seconds']<=2700
    path.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2),flush=True)

def full():
    pilot=json.loads((OUT/'pilot.json').read_text(encoding='utf-8')); assert pilot['go']
    if list(OUT.glob('fold_*.npz')): raise FileExistsError('Existing P30 outputs')
    start=time.perf_counter(); deadline=start+2700-pilot['seconds']-60
    d=load(); timings=[]
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        deadline_check(deadline); t0=time.perf_counter()
        tr=d.iloc[it].copy(); tr=tr[tr.price_firm.eq(0)]
        va=d.iloc[iv].copy(); flex=va.price_firm.eq(0).to_numpy()
        with np.load(ROOT/f'research/campagne_p22/fold_{fold}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            s9=.75*z['s8']+.25*z['shared']
        model=Pipeline().fit(tr,deadline)
        pp,pr,aux=model.predict(va.iloc[np.flatnonzero(flex)].drop(columns='discount'))
        preds={}
        for name,p in pp.items():
            a=s9.copy(); a[flex]=p; preds[name]=a
        for name in ('inv','direct'):
            a=s9.copy(); a[flex]=.5*s9[flex]+.5*pp[name]; preds['mix_'+name]=a
        preds['s9']=s9
        assert all(np.isfinite(p).all() for p in preds.values())
        np.savez_compressed(OUT/f'fold_{fold}.npz',idx=iv,flex=flex,**preds,
                            **{'prob_'+k:v for k,v in pr.items()},**aux)
        np.savez_compressed(OUT/f'params_{fold}.npz',**model.parameters())
        info=dict(fold=fold,seconds=time.perf_counter()-t0,models=model.info,
                  normalization_max=float(max(abs(p.sum(axis=1)-1).max() for p in pr.values())))
        (OUT/f'fold_{fold}.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        timings.append(info['seconds']); print('pli',fold,'secondes',round(timings[-1],2),flush=True)
    info=dict(seconds=time.perf_counter()-start,pilot_seconds=pilot['seconds'],fold_seconds=timings,
        seed=220319,train_sha256=TRAIN_SHA,reserved_seeds_used=[],
        script_sha256=sha(OUT/'worker.py'),model_sha256=sha(OUT/'model.py'),
        common_sha256=sha(OUT/'common.py'),protocol_sha256=sha(OUT/'PROTOCOLE.md'))
    (OUT/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')

if __name__=='__main__':
    if sys.argv[1:] == ['pilot']: pilot()
    elif sys.argv[1:] == ['full']: full()
    else: raise SystemExit('Use pilot or full')
