"""Fixed exploratory post-processing of archived OOF predictions, no fitting."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def main():
    d = pd.read_csv(ROOT/'data/train.csv')
    assert hashlib.sha256((ROOT/'data/train.csv').read_bytes()).hexdigest() == 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    with np.load(ROOT/'research/campagne_p21/p21a_fixed_oof.npz', allow_pickle=False) as z:
        assert np.array_equal(z['idx'],np.arange(len(d)))
        p, a, fold = z['A_D_50_50'].copy(), z['P20A'].copy(), z['fold'].copy()
    with np.load(ROOT/'research/campagne_p20/p20d_oof.npz', allow_pickle=False) as z:
        assert np.array_equal(z['idx'],np.arange(len(d))) and np.array_equal(z['fold'],fold)
        old, new = z['S5'].copy(), z['new'].copy()
    assert np.array_equal(p,(a+(old+new)/2)/2)
    y = d.discount.to_numpy(float)
    candidates = {'round_0.1':np.round(p,1), 'round_0.3':np.round(p/.3)*.3,
                  'median_three_branches':np.median(np.stack([a,old,new]),axis=0)}
    gain = np.column_stack([abs(y-p)-abs(y-v) for v in candidates.values()])
    codes, sellers = pd.factorize(d.seller_id.astype(str)); n = len(sellers)
    sums = np.column_stack([np.bincount(codes,weights=gain[:,j],minlength=n) for j in range(gain.shape[1])])
    counts = np.bincount(codes,minlength=n); rng = np.random.default_rng(241217); boot = np.empty((3000,3))
    for j in range(0,3000,100):
        ix = rng.integers(0,n,size=(100,n)); boot[j:j+100] = sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    mu = gain.mean(0); se = boot.std(0,ddof=1)
    q = np.quantile(np.max(abs((boot-mu)/np.where(se>0,se,1)),axis=1),.95)
    report = {'scope':'fixed post-processing of development OOF only; not independent confirmation',
              'baseline_mae':float(abs(y-p).mean()), 'results':{}}
    for j,(name,v) in enumerate(candidates.items()):
        report['results'][name] = {'mae':float(abs(y-v).mean()),'gain':float(mu[j]),
            'simultaneous_ci95':[float(mu[j]-q*se[j]),float(mu[j]+q*se[j])],
            'fold_gains':[float(gain[fold==f,j].mean()) for f in np.unique(fold)]}
    (OUT/'discrete_aggregation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
