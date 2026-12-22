"""Quick exploratory screen of seller-level signed S8 residual history.

Uses archived OOF predictions only. The base predictions are not nested for
this secondary screen, so a positive result needs a fully nested experiment.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SHA = 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'

def main():
    path = ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    d = pd.read_csv(path); t = pd.read_csv(ROOT/'data/test.csv', usecols=['seller_id'])
    with np.load(ROOT/'research/campagne_p21/p21a_fixed_oof.npz', allow_pickle=False) as z:
        assert np.array_equal(z['idx'], np.arange(len(d)))
        p, fold = z['A_D_50_50'].copy(), z['fold'].copy()
    y = d.discount.to_numpy(float); r = y-p
    neg = d.price_firm.eq(0).to_numpy(); sid = d.seller_id.astype(str).to_numpy()
    corr = np.zeros(len(d)); count = np.zeros(len(d), int)
    for f in np.unique(fold):
        tr = (fold!=f)&neg; va = (fold==f)&neg
        hist = pd.DataFrame({'seller':sid[tr], 'r':r[tr]}).groupby('seller').r.agg(['median','size'])
        n = pd.Series(sid[va]).map(hist['size']).fillna(0).to_numpy(float)
        m = pd.Series(sid[va]).map(hist['median']).fillna(0).to_numpy(float)
        count[va] = n.astype(int)
        # Fixed prior strength of five observations, centered at zero.
        corr[va] = n/(n+5)*m
    pred = np.maximum(0, p+corr)
    gain = abs(y-p)-abs(y-pred)
    codes, sellers = pd.factorize(sid); ns = len(sellers)
    sums = np.bincount(codes, weights=gain, minlength=ns)
    counts = np.bincount(codes, minlength=ns); rng = np.random.default_rng(241216)
    boot = np.empty(3000)
    for j in range(0,3000,100):
        ix = rng.integers(0,ns,size=(100,ns)); boot[j:j+100] = sums[ix].sum(1)/counts[ix].sum(1)
    masks = {'all':np.ones(len(d),bool),'neg':neg,'neg_no_history':neg&(count==0),
             'neg_1_4':neg&(count>=1)&(count<=4),'neg_5plus':neg&(count>=5),
             'neg_dealer':neg&d.seller_type.eq('dealer').to_numpy(),
             'neg_private':neg&d.seller_type.eq('private').to_numpy()}
    seg = {k:{'n':int(v.sum()),'baseline_mae':float(abs(y[v]-p[v]).mean()),
              'screen_mae':float(abs(y[v]-pred[v]).mean()),'gain':float(gain[v].mean())} for k,v in masks.items() if v.any()}
    report = {'scope':'non-nested exploratory screen; cannot validate a candidate',
        'prior_strength':5,'train_sha256':SHA,'s8_mae':float(abs(y-p).mean()),
        'screen_mae':float(abs(y-pred).mean()),'gain':float(gain.mean()),
        'seller_bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist(),
        'fold_gains':[float(gain[fold==f].mean()) for f in np.unique(fold)],
        'test_seller_seen_rows':int(t.seller_id.astype(str).isin(set(sid)).sum()),
        'test_rows':len(t),'segments':seg}
    (OUT/'seller_history.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
