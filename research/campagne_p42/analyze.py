"""Analyse des OOF P42, sans réentraînement."""
from . import model as m
from .run import load, save, sha, OUT, ROOT
import time
import numpy as np
import pandas as pd


def main():
    start=time.perf_counter()
    d,s9,splits=load(); y=d.discount.to_numpy(float); n=len(d)
    fold=np.empty(n,int); pred={k:np.empty(n) for k in ('base','full')}
    probs={k:np.empty((n,len(m.T))) for k in pred}
    p22=np.empty(n)
    for j,(_,iv) in enumerate(splits,1):
        with np.load(OUT/f'fold_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv) and np.array_equal(z['s9'],s9[iv])
            for k in pred:
                pred[k][iv]=z[k]; probs[k][iv]=z[k+'_prob']
        with np.load(ROOT/f'research/campagne_p22/fold_{j}.npz',allow_pickle=False) as z:
            p22[iv]=z['shared']
        fold[iv]=j
    flex=d.price_firm.eq(0).to_numpy()
    for k in pred:
        assert np.isfinite(probs[k]).all() and np.max(np.diff(probs[k],axis=1))<1e-10
        pred[k][~flex]=s9[~flex]
    pred['s9']=s9; pred['p22']=p22
    pred['blend']=np.where(flex,.5*s9+.5*pred['full'],s9)
    losses={k:abs(y-p) for k,p in pred.items()}
    scores={k:dict(mae=float(v.mean()),fold_mae=[float(v[fold==j].mean()) for j in range(1,6)])
            for k,v in losses.items()}
    contrasts={'full_vs_s9':('s9','full'),'full_vs_base':('base','full')}
    gains=np.column_stack([losses[a]-losses[b] for a,b in contrasts.values()])
    bootinfo={}
    for key,labels,seed in [('seller',d.seller_id.astype(str),350035),
                            ('make_model',d.make.astype(str)+'|'+d.model.astype(str),350036)]:
        codes,levels=pd.factorize(labels); ng=len(levels)
        counts=np.bincount(codes,minlength=ng)
        sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=ng) for j in range(2)])
        rng=np.random.default_rng(seed); draws=np.empty((10000,2))
        for i in range(0,10000,40):
            ix=rng.integers(0,ng,size=(min(40,10000-i),ng))
            draws[i:i+len(ix)]=sums[ix].sum(axis=1)/counts[ix].sum(axis=1)[:,None]
        bootinfo[key]={k:dict(lower_corrected=float(np.quantile(draws[:,j],.0125)),
                              upper_corrected=float(np.quantile(draws[:,j],.9875)),
                              upper_95=float(np.quantile(draws[:,j],.95)))
                       for j,k in enumerate(contrasts)}
    comparisons={}
    for j,(k,(a,b)) in enumerate(contrasts.items()):
        g=gains[:,j]; fg=[float(g[fold==f].mean()) for f in range(1,6)]
        comparisons[k]=dict(gain=float(g.mean()),fold_gain=fg,
            favorable_folds=sum(v>0 for v in fg),leave_one_fold_out=[float(g[fold!=f].mean()) for f in range(1,6)],
            seller=bootinfo['seller'][k],make_model=bootinfo['make_model'][k])
    masks={'negociables':flex,'fermes':~flex,'dealer':d.seller_type.eq('dealer').to_numpy(),
           'private':d.seller_type.eq('private').to_numpy(),'km_absent':d.km.isna().to_numpy(),
           'km_present':d.km.notna().to_numpy(),'anciens':d.reg_year.le(2011).to_numpy(),
           'anciens_neg_sans_km':flex & d.reg_year.le(2011).to_numpy() & d.km.isna().to_numpy(),
           'entretien_non':d.service_history.eq('non').to_numpy(),
           'entretien_absent':d.service_history.isna().to_numpy(),
           'remise_15plus':y>=15}
    segments={k:dict(n=int(mask.sum()),**{name:float(v[mask].mean()) for name,v in losses.items()})
              for k,mask in masks.items() if mask.any()}
    thresholds={}
    for k in ('base','full'):
        b=m.brier(y[flex],probs[k][flex]); pp=probs[k][flex]; yy=y[flex]
        rows={}
        for t in (0,.3,1,3,6,10,15,25,40):
            j=int(np.flatnonzero(m.T==t)[0]); p=pp[:,j]; near=(p>=.4)&(p<=.6)
            rows[str(t)]=dict(brier=float(b[j]),mean_prob=float(p.mean()),observed=float((yy>t).mean()),
                near_half_n=int(near.sum()),near_half_pred=float(p[near].mean()) if near.any() else None,
                near_half_observed=float((yy[near]>t).mean()) if near.any() else None)
        thresholds[k]=dict(brier_by_threshold=rows,integrated_brier_3_15=m.integrated_3_15(b))
    integrated={k:float(abs(np.clip(y[flex],3,15)-np.clip(p[flex],3,15)).mean())
                for k,p in pred.items()}
    threshold_cost={}
    cy=np.clip(y[flex],3,15)
    for k,p in pred.items():
        cp=np.clip(p[flex],3,15)
        threshold_cost[k]=dict(false_exceedance=float(np.maximum(cp-cy,0).mean()),
                               missed_exceedance=float(np.maximum(cy-cp,0).mean()))
    complement={k:dict(residual_corr=float(np.corrcoef(y-s9,y-p)[0,1]),
                      opposite_sign=int(np.sum((y-s9)*(y-p)<0)),
                      mean_abs_prediction_delta=float(abs(p-s9).mean())) for k,p in pred.items() if k!='s9'}
    info=dict(scores=scores,comparisons=comparisons,segments=segments,thresholds=thresholds,
              integrated_absolute_3_15_flex=integrated,complementarity=complement,
              threshold_cost_3_15_flex=threshold_cost,
              bootstrap=dict(draws=10000,lower_quantile=.0125,groupings=['seller','make_model']),
              seconds=time.perf_counter()-start)
    save(OUT/'results.json',info)
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),idx=np.arange(n),fold=fold,
                        thresholds=m.T,**pred,base_prob=probs['base'],full_prob=probs['full'])
    pd.DataFrame.from_dict(segments,orient='index').to_csv(OUT/'segments.csv',index_label='segment')
    print('SCORES', {k:round(v['mae'],6) for k,v in scores.items()},flush=True)
    print('CONTRASTS',comparisons,flush=True)


if __name__=='__main__': main()
