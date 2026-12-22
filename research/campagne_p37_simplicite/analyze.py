"""Analyse des sorties gelées P37. Aucun ajustement."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from . import run
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

O=run.OUT
def main():
    d=run.clean(pd.read_csv(run.ROOT/'data/train.csv',usecols=run.COLS))
    y=d.discount.to_numpy(float); n=len(d)
    p={k:np.full(n,np.nan) for k in 'ABC'}; fold=np.zeros(n,int)
    info=[]
    for j,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        with np.load(O/f'fold_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            for k in p: p[k][iv]=z[k]
        fold[iv]=j
        info.append(__import__('json').loads((O/f'fold_{j}_info.json').read_text(encoding='utf-8')))
    # Les références S9 ne sont ouvertes qu'après gel des trois sorties.
    with np.load(run.ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id) and np.array_equal(z['fold'],fold)
        p['S9']=z['s9'].copy()
    assert all(np.isfinite(v).all() and ((v>=0)&(v<=100)).all() for v in p.values())
    firm=d.price_firm.eq(1).to_numpy(); neg=~firm; miss=d.km.isna().to_numpy()
    old=d.reg_year.le(2011).to_numpy(); pro=d.seller_type.eq('dealer').to_numpy()
    assert all(np.all(p[k][firm]==0) for k in 'ABC')
    loss={k:abs(y-v) for k,v in p.items()}
    scores={k:dict(mae=float(l.mean()),fold_mae=[float(l[fold==j].mean()) for j in range(1,6)],
        prediction_mean=float(p[k].mean()),prediction_std=float(p[k].std()),
        fold_gain_vs_s9=[float((loss['S9']-l)[fold==j].mean()) for j in range(1,6)])
        for k,l in loss.items()}
    pairs=[('B','A'),('C','B'),('A','S9'),('B','S9'),('C','S9')]
    sellers=pd.read_csv(run.ROOT/'data/train.csv',usecols=['seller_id']).seller_id.astype(str)
    _,codes=np.unique(sellers,return_inverse=True)
    ng=codes.max()+1; counts=np.bincount(codes,minlength=ng)
    sums=np.array([np.bincount(codes,weights=loss[b]-loss[a],minlength=ng) for a,b in pairs])
    rng=np.random.default_rng(370001); samples=np.empty((5000,len(pairs)))
    for i in range(len(samples)):
        w=np.bincount(rng.integers(0,ng,ng),minlength=ng)
        samples[i]=(sums@w)/(counts@w)
    contrasts={}
    for j,(a,b) in enumerate(pairs):
        g=loss[b]-loss[a]; fg=[float(g[fold==k].mean()) for k in range(1,6)]
        contrasts[a+'_vs_'+b]=dict(gain=float(g.mean()),fold_gain=fg,
            favorable_folds=sum(v>0 for v in fg),lower_corrected=float(np.quantile(samples[:,j],.05/5)),
            ci95_simultaneous=[float(np.quantile(samples[:,j],.05/10)),
                               float(np.quantile(samples[:,j],1-.05/10))],
            upper_descriptive=float(np.quantile(samples[:,j],1-.05/5)),
            leave_one_fold_gain=[float(g[fold!=k].mean()) for k in range(1,6)])
    masks=dict(all=np.ones(n,bool),firm=firm,neg=neg,neg_dealer=neg&pro,neg_private=neg&~pro,
        neg_km_missing=neg&miss,neg_km_known=neg&~miss,neg_old=neg&old,
        neg_old_missing=neg&old&miss,neg_recent_missing=neg&~old&miss)
    # Couverture de la comparaison marque–modèle, sans utiliser les remises.
    fallback=np.zeros(n,bool)
    for j in range(1,6):
        ref=d[fold!=j].groupby(['make','model']).size()
        ix=np.flatnonzero(fold==j)
        keys=pd.MultiIndex.from_frame(d.iloc[ix][['make','model']])
        fallback[ix]=ref.reindex(keys).fillna(0).to_numpy()<5
    masks.update(neg_fallback=neg&fallback,neg_reference=neg&~fallback)
    rows=[]
    for name,m in masks.items():
        for k in p:
            rows.append(dict(segment=name,n=int(m.sum()),model=k,mae=float(loss[k][m].mean()),
                gain_vs_s9=float((loss['S9']-loss[k])[m].mean()),
                median_residual=float(np.median((y-p[k])[m]))))
    pd.DataFrame(rows).to_csv(O/'segments.csv',index=False)
    def passes(key,threshold):
        c=contrasts[key]
        return c['gain']>=threshold and c['favorable_folds']>=4
    b_ok=passes('B_vs_A',.01)
    ccomp='B' if b_ok else 'A'
    cg=loss[ccomp]-loss['C']
    c_ok=bool(cg.mean()>=.03 and sum(cg[fold==j].mean()>0 for j in range(1,6))>=4)
    selected=[k for k in 'ABC' if passes(k+'_vs_S9',.03) and contrasts[k+'_vs_S9']['lower_corrected']>0]
    result=dict(seed=220319,n=n,scores=scores,contrasts=contrasts,bootstrap=dict(draws=5000,
        seed=370001,clusters=int(ng),method='paired seller cluster, row-weighted ratio, one-sided Bonferroni 0.05/5; supplementary two-sided 0.05/10'),
        simplicity=dict(B_vs_A_justified=bool(b_ok),C_comparator=ccomp,C_gain=float(cg.mean()),
            C_favorable_folds=int(sum(cg[fold==j].mean()>0 for j in range(1,6))),C_justified=c_ok),
        replace_s9_candidates=selected,selected_params=[r['selected'] for r in info],
        convergence=dict(inner_fits=sum(len(v['folds']) for r in info for v in r['inner'].values()),
            inner_nonconverged=sum(not x['ok'] for r in info for v in r['inner'].values() for x in v['folds']),
            outer_fits=15,outer_nonconverged=sum(not x['ok'] for r in info for x in r['outer'].values())),
        seconds=__import__('json').loads((O/'run_info.json').read_text(encoding='utf-8'))['seconds'])
    np.savez_compressed(O/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),idx=np.arange(n),fold=fold,y=y,**p)
    result['oof_sha256']=run.sha(O/'oof_aligned.npz')
    run.save('results.json',result)

if __name__=='__main__': main()
