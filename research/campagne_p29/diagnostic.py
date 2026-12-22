"""Analyse descriptive de la cible officielle, sans entraînement."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
COLS = ['discount', 'seller_type', 'price_firm', 'reg_year', 'km',
        'city', 'price_mad', 'n_photos', 'service_history']

def main():
    path = ROOT / 'data/train.csv'
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d = pd.read_csv(path, usecols=COLS)
    y = d.discount.to_numpy(float)
    assert np.isfinite(y).all() and (y >= 0).all() and (y <= 100).all()
    d['age'] = pd.cut(d.reg_year, [0, 2005, 2011, 2015, 2020, np.inf])
    d['km_missing'] = d.km.isna()
    d['photos'] = pd.cut(d.n_photos, [-np.inf, 2, 5, 10, np.inf])
    px = d.price_mad.where(d.price_mad >= 1000, d.price_mad * 1000)
    d['price_band'] = pd.qcut(px, 5, duplicates='drop')
    d['zero'] = d.discount.eq(0)
    d['minimal'] = d.discount.eq(.3)
    d['positive'] = d.discount.gt(0)
    groups, tests = [], []
    for key in ('seller_type', 'price_firm', 'age', 'km_missing', 'city',
                'price_band', 'photos', 'service_history'):
        for value, g in d.groupby(key, observed=True, dropna=False):
            n, pos = len(g), int(g.positive.sum())
            groups.append(dict(variable=key, group=str(value), n=n, positive=pos,
                zeros=int(g.zero.sum()), minimal=int(g.minimal.sum()),
                p_zero=float(g.zero.mean()), p_min_given_pos=float(g.minimal.sum()/pos) if pos else None))
        g = d[d.positive].groupby(key, observed=True, dropna=False).minimal.agg(['sum', 'count'])
        g = g[g['count'] >= 20]
        if len(g) > 1:
            table = np.column_stack([g['sum'], g['count']-g['sum']])
            chi, p, df, expected = chi2_contingency(table)
            tests.append(dict(variable=key, groups=len(g), n=int(g['count'].sum()),
                              chi2=float(chi), df=int(df), p=float(p), min_expected=float(expected.min())))
    rounded = np.rint(y*10).astype(int)
    exact_tenth = np.isclose(y*10, rounded, atol=1e-8, rtol=0)
    tail = y > .3
    integers = tail & np.isclose(y, np.rint(y), atol=1e-8, rtol=0)
    halves = tail & np.isclose(y*2, np.rint(y*2), atol=1e-8, rtol=0)
    fives = tail & np.isclose(y/5, np.rint(y/5), atol=1e-8, rtol=0)
    support = pd.Series(y).value_counts().sort_index()
    near = {f'{i/10:.1f}': int(support.get(i/10, 0)) for i in range(0, 21)}
    peaks = []
    for i in range(1, int(np.floor(np.max(y)))+1):
        c = int(support.get(float(i), 0))
        left, right = int(support.get(round(i-.1, 1), 0)), int(support.get(round(i+.1, 1), 0))
        peaks.append(dict(value=i, count=c, neighbours_mean=(left+right)/2))
    result = dict(rows=len(y), sha256=sha, min=float(y.min()), max=float(y.max()),
        zero=int((y==0).sum()), exact_03=int((y==.3).sum()),
        between_0_03=int(((y>0)&(y<.3)).sum()), all_on_tenth=int(exact_tenth.sum()),
        tail_n=int(tail.sum()), tail_integer=int(integers.sum()), tail_half=int(halves.sum()),
        tail_multiple_five=int(fives.sum()), near_zero_counts=near, integer_peaks=peaks,
        heterogeneity_tests=tests)
    (OUT/'diagnostic.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    pd.DataFrame(groups).to_csv(OUT/'populations.csv', index=False)
    print(json.dumps({k:v for k,v in result.items() if k != 'integer_peaks'}, indent=2))

if __name__ == '__main__':
    main()
