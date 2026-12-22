"""Analyse des prédictions P38 gelées. Aucun entraînement."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
from . import run
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import json

O=run.OUT
def main():
    d=pd.read_csv(run.ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
    n=len(d); y=d.discount.to_numpy(float); fold=np.zeros(n,int)
    names=[f'{m}_{r}_{z}' for m in run.KINDS for r in run.REPS for z in (0,1)]
    p={k:np.full(n,np.nan) for k in names}; info=[]
    for j,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        with np.load(O/f'fold_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            for k in names: p[k][iv]=z[k]
        fold[iv]=j
        info.append(json.loads((O/f'fold_{j}_info.json').read_text(encoding='utf-8')))
    with np.load(run.ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id) and np.array_equal(z['fold'],fold)
        p['S9']=z['s9'].copy()
    assert all(np.isfinite(v).all() and ((v>=0)&(v<=100)).all() for v in p.values())
    firm=d.price_firm.eq(1).to_numpy(); neg=~firm; miss=d.km.isna().to_numpy()
    old=d.reg_year.le(2011).to_numpy(); pro=d.seller_type.eq('dealer').to_numpy()
    assert all((p[k][firm]==0).all() for k in names)
    loss={k:abs(y-v) for k,v in p.items()}
    scores={k:dict(mae=float(l.mean()),fold_mae=[float(l[fold==j].mean()) for j in range(1,6)],
        residual_corr_s9_neg=float(np.corrcoef((y-p[k])[neg],(y-p['S9'])[neg])[0,1]))
        for k,l in loss.items()}
    pairs=[]
    for rep in run.REPS:
        for z in (0,1):
            for a,b in [('lgb','hgb'),('cat','hgb'),('cat','lgb')]:
                pairs.append((f'{a}_{rep}_{z}',f'{b}_{rep}_{z}','modele'))
    for m in run.KINDS:
        for z in (0,1): pairs.append((f'{m}_full_{z}',f'{m}_base_{z}','representation'))
        for rep in run.REPS: pairs.append((f'{m}_{rep}_1',f'{m}_{rep}_0','prix_relatif'))
    pairs += [(k,'S9','reference') for k in names]
    _,codes=np.unique(d.seller_id.astype(str),return_inverse=True)
    ng=int(codes.max()+1); counts=np.bincount(codes,minlength=ng)
    sums=np.array([np.bincount(codes,weights=loss[b]-loss[a],minlength=ng) for a,b,_ in pairs])
    rng=np.random.default_rng(380001); draws=np.empty((5000,len(pairs)))
    for start in range(0,5000,100):
        w=np.array([np.bincount(rng.integers(0,ng,ng),minlength=ng) for _ in range(100)])
        draws[start:start+100]=(w@sums.T)/(w@counts)[:,None]
    alpha=.05/(2*len(pairs)); contrasts={}
    for j,(a,b,group) in enumerate(pairs):
        delta=loss[b]-loss[a]
        contrasts[a+'_vs_'+b]=dict(type=group,gain=float(delta.mean()),
            fold_gain=[float(delta[fold==k].mean()) for k in range(1,6)],
            favorable_folds=int(sum(delta[fold==k].mean()>0 for k in range(1,6))),
            corrected_ci=[float(v) for v in np.quantile(draws[:,j],[alpha,1-alpha])])
    rare=np.zeros(n,bool)
    keys=pd.MultiIndex.from_frame(d[['make','model']])
    for j in range(1,6):
        counts_mm=d.loc[fold!=j].groupby(['make','model']).size()
        rare[fold==j]=counts_mm.reindex(keys[fold==j]).fillna(0).to_numpy()<5
    masks=dict(all=np.ones(n,bool),firm=firm,neg=neg,neg_dealer=neg&pro,neg_private=neg&~pro,
        neg_old=neg&old,neg_recent=neg&~old,neg_km_missing=neg&miss,neg_km_known=neg&~miss,
        neg_old_missing=neg&old&miss,neg_rare=neg&rare,neg_common=neg&~rare)
    rows=[dict(segment=s,n=int(m.sum()),model=k,mae=float(l[m].mean()),
               gain_vs_s9=float((loss['S9']-l)[m].mean()))
          for s,m in masks.items() for k,l in loss.items() if m.any()]
    pd.DataFrame(rows).to_csv(O/'segments.csv',index=False)
    timing={m:dict(inner=sum(t['seconds'] for r in info for t0 in r['inner']
                            for k,t in t0.items() if k.startswith(m+':')),
                   outer=sum(v for r in info for k,v in r['fit_seconds'].items() if k.startswith(m+'_')))
            for m in run.KINDS}
    candidates=[k for k in names if contrasts[k+'_vs_S9']['gain']>=.03 and
        contrasts[k+'_vs_S9']['favorable_folds']>=4 and contrasts[k+'_vs_S9']['corrected_ci'][0]>0]
    np.savez_compressed(O/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),idx=np.arange(n),fold=fold,y=y,**p)
    run.save('results.json',dict(seed=220319,n=n,scores=scores,contrasts=contrasts,selected=candidates,
        bootstrap=dict(draws=5000,seed=380001,clusters=ng,contrasts=len(pairs),
            method='paired seller cluster, row-weighted ratio, two-sided Bonferroni'),
        fit_seconds=timing,selected_capacity=[r['selected'] for r in info],
        seconds=json.loads((O/'run_info.json').read_text(encoding='utf-8'))['seconds'],
        oof_sha256=run.sha(O/'oof_aligned.npz')))

if __name__=='__main__': main()
