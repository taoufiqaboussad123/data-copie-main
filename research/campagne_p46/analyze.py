"""Évaluation appariée des prédictions figées P46."""
from .run import OUT, ROOT, adaptive
from research.campagne_p44.run import correction
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def main():
    d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
    y=d.discount.to_numpy(float)
    codes,labels=pd.factorize(d.seller_id.astype(str))
    ng=len(labels)
    counts=np.bincount(codes,minlength=ng)
    results={}
    for seed in (460001,460002):
        preds={k:np.empty(len(d)) for k in ('s9','p44','p45')}
        fold=np.empty(len(d),int)
        for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=seed).split(d),1):
            with np.load(OUT/f'fold_{seed}_{j}.npz',allow_pickle=False) as z:
                assert np.array_equal(z['idx'],iv) and np.array_equal(z['id'],d.id.iloc[iv])
                for k in preds: preds[k][iv]=z[k]
            q=d.iloc[iv].copy(); q['discount']=np.nan
            p44,_=correction(d.iloc[it],q,preds['s9'][iv])
            p45=adaptive(d.iloc[it],q,preds['s9'][iv])
            assert np.allclose(p44,preds['p44'][iv],rtol=0,atol=1e-12)
            assert np.allclose(p45,preds['p45'][iv],rtol=0,atol=1e-12)
            fold[iv]=j
        losses={k:abs(y-v) for k,v in preds.items()}
        comparisons={}
        for ref in ('s9','p44'):
            gain=losses[ref]-losses['p45']
            sums=np.bincount(codes,weights=gain,minlength=ng)
            rng=np.random.default_rng(seed)
            draws=[]
            for _ in range(100):
                ix=rng.integers(0,ng,size=(50,ng))
                draws.extend(sums[ix].sum(1)/counts[ix].sum(1))
            fg=[float(gain[fold==j].mean()) for j in range(1,6)]
            comparisons[ref]=dict(gain=float(gain.mean()),fold_gain=fg,
                favorable_folds=sum(v>0 for v in fg),seller_ci95=np.quantile(draws,[.025,.975]).tolist())
        results[str(seed)]=dict(mae={k:float(v.mean()) for k,v in losses.items()},comparisons=comparisons)
        np.savez_compressed(OUT/f'oof_{seed}.npz',id=d.id.to_numpy(dtype=str),fold=fold,**preds)
    confirmed=all(c['gain']>0 and c['favorable_folds']>=4 and c['seller_ci95'][0]>0
                  for r in results.values() for c in r['comparisons'].values())
    record=dict(confirmed=confirmed,seeds=results)
    (OUT/'results.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    print(json.dumps(record,indent=2))


if __name__=='__main__': main()
