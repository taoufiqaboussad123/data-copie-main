"""Budgeted nested Ridge selection; preserve the first full fold."""
import time, json
from research.campagne_p25 import run as r
from research.campagne_p25 import ridge_stage as h
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import KFold
from kit.data import DATA
from kit.research_missingness_local_20261213 import HGB_PARAMS
from research.campagne_01 import decote as dec

OUT=r.ROOT/'research/campagne_p25bis'; ALPHAS=(1.5,.5,5.,15.); CFG=(15,25,10)
def select(tr,fold):
    losses={a:[] for a in ALPHAS}
    for j,(ia,ib) in enumerate(KFold(2,shuffle=True,random_state=251000+fold).split(tr)):
        ti=tr.iloc[ia].copy(); qi=tr.iloc[ib].copy(); qi['discount']=np.nan
        f=100+10*fold+j; seed=r.SEED+100*f
        x,v=r.features(ti,qi,seed,False,'A')
        flex=np.flatnonzero(ti.price_firm.to_numpy()==0); firm=qi.price_firm.to_numpy()==1
        truth=tr.discount.to_numpy(float)[ib]
        for alpha in ALPHAS:
            r.check()
            xx=x.copy(); vv=v.copy()
            if alpha!=1.5:
                vals=h.ridge_values(ti,qi,seed+37,5,alpha,'A')
                for c,(a,b) in vals.items(): xx[c]=a; vv[c]=b
            a,b=r.dense(xx,vv,10)
            m=HGB(**dict(HGB_PARAMS,random_state=r.SEED+f)).fit(a[flex],ti.discount.to_numpy(float)[flex])
            p=np.maximum(0,m.predict(b)); p[firm]=0.
            losses[alpha].extend(abs(truth-p).tolist())
    return min(ALPHAS,key=lambda a:(np.mean(losses[a]),ALPHAS.index(a))),{str(a):float(np.mean(losses[a])) for a in ALPHAS}

def main():
    start=time.perf_counter(); r.DEADLINE=start+750
    assert r.sha(DATA/'train.csv')==r.TRAIN_SHA
    if list(OUT.glob('final_fold_*.npz')): raise FileExistsError('Final outputs exist')
    prior=json.loads((OUT/'progress.json').read_text()); assert len(prior['records'])==1
    d=pd.read_csv(DATA/'train.csv'); y=d.discount.to_numpy(float); records=[]; times=[]
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        r.check(); t0=time.perf_counter()
        with np.load(r.ROOT/f'research/campagne_p22/fold_{fold}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); ref=z['s8'].copy()
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        chosen,inner=select(tr,fold)
        zq=dec.normalized(q,'deux'); lp=np.log(zq.price_mad.to_numpy(float))
        ln=np.log(zq.price_mad.to_numpy(float)*(1-y[iv]/100))
        aux={}; base=None
        for alpha in ALPHAS:
            vals=h.ridge_values(tr,q,r.SEED+100*fold+37,5,alpha,'A')
            aa=vals['aux_A'][1]; bb=vals['aux_B'][1]
            if alpha==1.5: base=(aa,bb)
            aux[str(alpha)]=dict(log_net_mae=float(abs(ln-(lp-aa-bb)).mean()),
                A_mean_abs_change=float(abs(aa-base[0]).mean()),B_mean_abs_change=float(abs(bb-base[1]).mean()))
        if fold==1:
            with np.load(OUT/'fold_1.npz',allow_pickle=False) as z:
                assert np.array_equal(z['idx'],iv) and np.array_equal(z['s8'],ref)
                key={.5:'alpha05',1.5:'alpha15',5.:'alpha5',15.:'alpha15hi'}[chosen]
                pred=z[key].copy()
            parity=prior['records'][0]['parity_max']
        elif chosen==1.5:
            pred=ref.copy(); parity=None
        else:
            bs=r.make_bundles(tr,q,fold); changed,_=h.adjusted(bs,tr,q,fold,chosen)
            pred,_=r.predict(changed,CFG); parity=None
            del bs,changed
        np.savez_compressed(OUT/f'final_fold_{fold}.npz',idx=iv,s8=ref,selected=pred)
        records.append(dict(fold=fold,chosen_alpha=chosen,inner_mae=inner,auxiliary=aux,
                            parity_max_first_fold=parity))
        times.append(time.perf_counter()-t0)
        (OUT/'final_progress.json').write_text(json.dumps(dict(records=records,fold_seconds=times,
              seconds=time.perf_counter()-start),indent=2),encoding='utf-8')
        print('fold',fold,'seconds',round(times[-1],1),'total',round(time.perf_counter()-start,1),flush=True)
    (OUT/'run_info.json').write_text(json.dumps(dict(records=records,fold_seconds=times,
        seconds=time.perf_counter()-start,prior_seconds_upper_bound=420,seed=220319,
        script_sha256=r.sha(OUT/'resume.py'),protocol_sha256=r.sha(OUT/'PROTOCOLE.md'),
        train_sha256=r.TRAIN_SHA,reserved_seeds_used=[]),indent=2),encoding='utf-8')
if __name__=='__main__': main()
