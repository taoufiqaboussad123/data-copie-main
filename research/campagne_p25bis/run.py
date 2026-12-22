"""Nested Ridge-alpha study with fixed-alpha OOF ablations."""
import time, json
from research.campagne_p25 import run as r
from research.campagne_p25 import ridge_stage as h
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from kit.data import DATA
from research.campagne_01 import decote as dec

OUT=r.ROOT/'research/campagne_p25bis'
ALPHAS=(1.5,.5,5.,15.)
CFG=(15,25,10)
def one(b,alpha,mode,tr,q,fold):
    changed,shift=h.change(b,tr,q,fold,mode,alpha)
    p,_=r.fit(changed,r.matrices(changed,CFG[2]),CFG)
    return p

def main():
    start=time.perf_counter(); r.DEADLINE=start+1180
    assert r.sha(DATA/'train.csv')==r.TRAIN_SHA
    if list(OUT.glob('fold_*.npz')) or (OUT/'run_info.json').exists():
        raise FileExistsError('P25-bis outputs exist')
    d=pd.read_csv(DATA/'train.csv'); y=d.discount.to_numpy(float)
    assert len(d)==5000 and d.id.is_unique
    records=[]; times=[]
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        r.check(); t0=time.perf_counter()
        with np.load(r.ROOT/f'research/campagne_p22/fold_{fold}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); ref=z['s8'].copy()
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        losses={a:[] for a in ALPHAS}
        for j,(ia,ib) in enumerate(KFold(2,shuffle=True,random_state=251000+fold).split(tr)):
            ti=tr.iloc[ia].copy(); qi=tr.iloc[ib].copy(); qi['discount']=np.nan
            f=100+10*fold+j
            b=r.bundle(ti,qi,f,'A')
            truth=tr.discount.to_numpy(float)[ib]
            for alpha in ALPHAS:
                p=one(b,alpha,'A',ti,qi,f)
                losses[alpha].extend(abs(truth-p).tolist())
            del b
        chosen=min(ALPHAS,key=lambda a:(np.mean(losses[a]),ALPHAS.index(a)))
        bs=r.make_bundles(tr,q,fold)
        base,_=r.predict(bs,CFG)
        parity=float(abs(base-ref).max())
        if parity>1e-9: raise AssertionError(f'S8 parity {fold}: {parity}')
        pred={}; aux={}; zq=dec.normalized(q,'deux')
        logp=np.log(zq.price_mad.to_numpy(float))
        lognet=np.log(zq.price_mad.to_numpy(float)*(1-y[iv]/100))
        base_a=bs[0]['v']['aux_A'].to_numpy(); base_b=bs[0]['v']['aux_B'].to_numpy()
        for alpha in ALPHAS:
            changed,shift=h.adjusted(bs,tr,q,fold,alpha)
            p=base if alpha==1.5 else r.predict(changed,CFG)[0]
            pred[str(alpha)]=p
            aa=changed[0]['v']['aux_A'].to_numpy(); bb=changed[0]['v']['aux_B'].to_numpy()
            aux[str(alpha)]=dict(log_net_mae=float(abs(lognet-(logp-aa-bb)).mean()),
                A_mean_abs_change=float(abs(aa-base_a).mean()),B_mean_abs_change=float(abs(bb-base_b).mean()))
            del changed
        selected=pred[str(chosen)]
        np.savez_compressed(OUT/f'fold_{fold}.npz',idx=iv,s8=ref,selected=selected,
            alpha05=pred['0.5'],alpha15=pred['1.5'],alpha5=pred['5.0'],alpha15hi=pred['15.0'])
        records.append(dict(fold=fold,chosen_alpha=chosen,parity_max=parity,
            inner_mae={str(a):float(np.mean(losses[a])) for a in ALPHAS},auxiliary=aux))
        times.append(time.perf_counter()-t0)
        (OUT/'progress.json').write_text(json.dumps(dict(records=records,fold_seconds=times,
            seconds=time.perf_counter()-start),indent=2),encoding='utf-8')
        print('fold',fold,'seconds',round(times[-1],1),'total',round(time.perf_counter()-start,1),flush=True)
        del bs
    (OUT/'run_info.json').write_text(json.dumps(dict(records=records,fold_seconds=times,
        seconds=time.perf_counter()-start,seed=220319,inner_seed_rule='251000 + fold',
        train_sha256=r.TRAIN_SHA,script_sha256=r.sha(OUT/'run.py'),
        protocol_sha256=r.sha(OUT/'PROTOCOLE.md'),reserved_seeds_used=[]),indent=2),encoding='utf-8')
if __name__=='__main__': main()
