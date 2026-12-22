"""Analyse des deux confirmations, à partir des prédictions sauvegardées."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .run import OUT, ROOT, correction


def main():
    data = pd.read_csv(ROOT/'data/train.csv', usecols=lambda c:c!='n_messages')
    results = {}
    for seed in (8173,9029):
        base, corrected = np.empty(len(data)), np.empty(len(data))
        fold, neighbors = np.empty(len(data),int), np.empty(len(data),int)
        for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=seed).split(data),1):
            with np.load(OUT/f'fold_{seed}_{j}.npz',allow_pickle=False) as z:
                assert np.array_equal(z['idx'],iv) and np.array_equal(z['id'],data.id.iloc[iv])
                base[iv], corrected[iv], neighbors[iv] = z['s9'],z['corrected'],z['neighbors']
            query=data.iloc[iv].copy(); query['discount']=np.nan
            replay,n=correction(data.iloc[it],query,base[iv])
            assert np.allclose(replay,corrected[iv],rtol=0,atol=1e-12) and np.array_equal(n,neighbors[iv])
            fold[iv]=j
        y=data.discount.to_numpy(float)
        a,b=abs(y-base),abs(y-corrected)
        gain=a-b
        groups={}
        for col in ('city','seller_type','price_firm'):
            groups[col]={str(k):dict(n=len(ix),base=float(a[ix].mean()),
                corrected=float(b[ix].mean()),gain=float(gain[ix].mean()))
                for k,ix in data.groupby(col).indices.items()}
        codes,labels=pd.factorize(data.seller_id.astype(str)); ng=len(labels)
        counts=np.bincount(codes); sums=np.bincount(codes,weights=gain)
        rng=np.random.default_rng(seed); boot=[]
        for _ in range(100):
            draw=rng.integers(0,ng,size=(50,ng))
            boot.extend(sums[draw].sum(1)/counts[draw].sum(1))
        results[str(seed)]=dict(base=float(a.mean()),corrected=float(b.mean()),gain=float(gain.mean()),
            fold_gain=[float(gain[fold==j].mean()) for j in range(1,6)],
            seller_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
            coverage=int(((neighbors>0)&data.price_firm.eq(0).to_numpy()).sum()),segments=groups)
        np.savez_compressed(OUT/f'oof_{seed}.npz',id=data.id.to_numpy(dtype=str),fold=fold,
                            s9=base,corrected=corrected,neighbors=neighbors)
    (OUT/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')
    for seed,r in results.items():
        print(seed,r['base'],r['corrected'],r['gain'],r['fold_gain'],r['seller_bootstrap_95'])


if __name__=='__main__': main()
