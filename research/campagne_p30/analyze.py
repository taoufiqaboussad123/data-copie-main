"""OOF evaluation only. True validation discounts enter scoring, never inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from diagnostic import classes

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
MODELS=('s9','prior','direct','inv','inv0','clip','mix_inv','mix_direct')
PROBS=('prior','direct','inv','inv0','clip')
CONTRASTS=(('mix_inv','s9'),('inv','direct'),('inv','prior'),('inv','inv0'),('mix_inv','mix_direct'))

def main():
    blocks=[]; info=[]
    for f in range(1,6):
        with np.load(OUT/f'fold_{f}.npz',allow_pickle=False) as z:
            b={k:z[k].copy() for k in z.files}
        b['fold']=np.full(len(b['idx']),f); blocks.append(b)
        info.append(json.loads((OUT/f'fold_{f}.json').read_text(encoding='utf-8')))
    idx=np.concatenate([b['idx'] for b in blocks]); order=np.argsort(idx)
    assert np.array_equal(idx[order],np.arange(5000))
    full={k:np.concatenate([b[k] for b in blocks])[order] for k in ('fold','flex')+MODELS}
    fi=np.concatenate([b['idx'][b['flex']] for b in blocks]); fo=np.argsort(fi); fi=fi[fo]
    assert np.array_equal(fi,np.flatnonzero(full['flex']))
    auxkeys=['prob_'+m for m in PROBS]+['loglike','loglike0','price_pit','price_log','price_clipped']
    aux={k:np.concatenate([b[k] for b in blocks])[fo] for k in auxkeys}
    np.savez_compressed(OUT/'oof_aligned.npz',idx=np.arange(5000),flex_idx=fi,**full,**aux)
    d=pd.read_csv(ROOT/'data/train.csv',usecols=['discount','price_firm','seller_type','reg_year','km'])
    y=d.discount.to_numpy(float); loss={m:abs(y-full[m]) for m in MODELS}
    fold=full['fold']; flex=full['flex']; assert np.array_equal(flex,d.price_firm.eq(0).to_numpy())
    for m in MODELS: assert np.array_equal(full[m][~flex],full['s9'][~flex])
    overall={m:dict(mae=float(loss[m].mean()),gain_s9=float((loss['s9']-loss[m]).mean()),
        flex_mae=float(loss[m][flex].mean()),fold_mae=[float(loss[m][fold==f].mean()) for f in range(1,6)])
        for m in MODELS}
    rng=np.random.default_rng(300320); draws=rng.integers(0,5,size=(10000,5))
    counts=np.array([(fold==f).sum() for f in range(1,6)]); contrasts=[]
    for a,b in CONTRASTS:
        delta=loss[b]-loss[a]; sums=np.array([delta[fold==f].sum() for f in range(1,6)])
        boot=sums[draws].sum(axis=1)/counts[draws].sum(axis=1); alpha=.05/len(CONTRASTS)
        contrasts.append(dict(candidate=a,reference=b,gain=float(delta.mean()),
            fold_gains=(sums/counts).tolist(),favorable_folds=int((sums>0).sum()),
            leave_one_fold_out=[float((sums.sum()-sums[i])/(counts.sum()-counts[i])) for i in range(5)],
            simultaneous_ci=np.quantile(boot,[alpha/2,1-alpha/2]).tolist()))
    masks={'all':np.ones(len(y),bool),'firm':~flex,'flex':flex,'old_flex_missing':
        d.reg_year.le(2011).to_numpy()&flex&d.km.isna().to_numpy(),
        'km_missing':d.km.isna().to_numpy(),'km_known':d.km.notna().to_numpy(),
        'price_extreme_flex':np.isin(np.arange(len(y)),fi[aux['price_clipped']]),
        'price_central_flex':np.isin(np.arange(len(y)),fi[~aux['price_clipped']])}
    for seller in d.seller_type.unique():
        masks['seller_'+str(seller)+'_flex']=d.seller_type.eq(seller).to_numpy()&flex
    rows=[]
    for seg,mask in masks.items():
        if not mask.any(): continue
        for m in MODELS:
            rows.append(dict(segment=seg,model=m,n=int(mask.sum()),mae=float(loss[m][mask].mean()),
                gain_s9=float((loss['s9'][mask]-loss[m][mask]).mean()),
                signed_error=float((y[mask]-full[m][mask]).mean())))
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    k=classes(y[fi]); onehot=np.eye(8)[k]; calibration={}; bins=[]
    for m in PROBS:
        p=aux['prob_'+m]; norm=float(abs(p.sum(axis=1)-1).max())
        assert np.isfinite(p).all() and (p>=-1e-12).all() and norm<1e-10
        entry=dict(n=len(k),logloss=float(-np.log(np.maximum(p[np.arange(len(k)),k],1e-300)).mean()),
            brier=float(((p-onehot)**2).sum(axis=1).mean()),normalization_max=norm,
            predicted_class=p.mean(axis=0).tolist(),observed_class=onehot.mean(axis=0).tolist())
        med=full[m][fi]; entry.update(median_lt=float((y[fi]<med).mean()),median_le=float((y[fi]<=med).mean()))
        for c in (0,1):
            prob=p[:,c]; observed=k==c
            for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
                ix=(prob>=lo)&((prob<hi) if hi<1 else (prob<=hi))
                if ix.any(): bins.append(dict(model=m,category=c,lower=float(lo),upper=float(hi),
                    n=int(ix.sum()),predicted=float(prob[ix].mean()),observed=float(observed[ix].mean())))
        calibration[m]=entry
    pd.DataFrame(bins).to_csv(OUT/'calibration_bins.csv',index=False)
    pit=aux['price_pit'][np.arange(len(k)),k]; ll=aux['loglike'][np.arange(len(k)),k]
    ll0=aux['loglike0'][np.arange(len(k)),k]; missing=d.km.isna().to_numpy()[fi]
    density=[]
    for label,mask in [('all',np.ones(len(k),bool)),('km_known',~missing),('km_missing',missing)]+[(f'class_{j}',k==j) for j in range(8)]:
        if mask.any(): density.append(dict(group=label,n=int(mask.sum()),nll=float(-ll[mask].mean()),
            nll_no_interaction=float(-ll0[mask].mean()),pit_below_05=float((pit[mask]<.05).mean()),
            pit_below_50=float((pit[mask]<.5).mean()),pit_below_95=float((pit[mask]<.95).mean())))
    result=dict(seed=220319,rows=len(y),negotiable=len(fi),overall=overall,contrasts=contrasts,
        calibration=calibration,price_density=density,price_clipped=int(aux['price_clipped'].sum()),
        timing=dict(folds=[i['seconds'] for i in info]),
        uncertainty='Bootstrap apparié de cinq blocs de plis, Bonferroni sur cinq contrastes. Descriptif fragile.')
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(overall=overall,contrasts=contrasts,calibration={m:{k:v for k,v in z.items() if k in ('logloss','brier','median_lt','median_le')} for m,z in calibration.items()},density=density[:3]),indent=2))
if __name__=='__main__': main()
