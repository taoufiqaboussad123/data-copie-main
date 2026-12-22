"""Exploratory calibration screen on archived S8 OOF predictions. No submissions.

This is descriptive: the archived base OOF models were trained on other folds,
which can include the rows used to assess a calibration fitted on those folds.
Any apparent gain requires fully nested validation before use.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TRAIN = ROOT/'data/train.csv'
ARCH = ROOT/'research/campagne_p21/p21a_fixed_oof.npz'
SHA = 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'

def main():
    assert hashlib.sha256(TRAIN.read_bytes()).hexdigest() == SHA
    d = pd.read_csv(TRAIN); test = pd.read_csv(ROOT/'data/test.csv')
    with np.load(ARCH, allow_pickle=False) as z:
        assert np.array_equal(z['idx'], np.arange(len(d)))
        p, fold = z['A_D_50_50'].copy(), z['fold'].copy()
    y = d.discount.to_numpy(float); neg = d.price_firm.eq(0).to_numpy()
    residual = y-p
    price = d.price_mad.to_numpy(float)
    price = np.where(price < 1000, price*1000, price)
    ip = np.rint(price).astype(np.int64)
    opts = d.filter(regex='^opt_')
    nopt = opts.sum(axis=1).to_numpy()
    miss = d[['km','version','body_type','color','service_history','seats','doors']].isna().sum(axis=1).to_numpy()
    roundness = np.select([ip%10000==0,ip%5000==0,ip%1000==0,ip%500==0,ip%100==0],
                          ['10k','5k','1k','500','100'], default='other')
    features = {
        'price_roundness': roundness,
        'price_last_100': (ip%100//10).astype(str),
        'price_raw_unit': (d.price_mad.to_numpy()<1000).astype(str),
        'options_count': np.minimum(nopt//2, 6).astype(str),
        'option_pattern': pd.util.hash_pandas_object(opts, index=False).to_numpy().astype(str),
        'missing_count': np.minimum(miss, 4).astype(str),
        'post_hour': (d.ad_hour.to_numpy()//4).astype(str),
        'post_weekday': d.ad_weekday.astype(str).to_numpy(),
        'post_month': d.post_month.astype(str).to_numpy(),
        'photos': np.minimum(d.n_photos.to_numpy()//2, 5).astype(str),
        'seller_age': pd.cut(d.seller_since_months, [-1,6,18,36,60,120,1000]).astype(str).to_numpy(),
        'seller_ads': pd.cut(d.seller_n_ads, [-1,1,3,10,30,100,10000]).astype(str).to_numpy(),
    }
    # Fixed coarse calibration cells, using only available predictors and OOF predictions.
    pred_bin = np.digitize(p, [.3,1.5,4,8,12,20])
    parent = np.array([f'{s}|{b}|{int(k)}' for s,b,k in zip(d.seller_type,pred_bin,d.km.isna())])
    def correction(keys, train, apply, fallback=None):
        vals = np.zeros(len(d)) if fallback is None else fallback.copy()
        a = pd.DataFrame({'key':keys[train], 'r':residual[train]})
        groups = {k:v.r.to_numpy() for k,v in a.groupby('key', sort=False)}
        for k in np.unique(keys[apply]):
            ix = apply & (keys==k); rr = groups.get(k)
            if rr is None: continue
            center = 0. if fallback is None else float(np.median(fallback[ix]))
            # Shrink small groups to the parent calibration using fixed pseudo-observations.
            vals[ix] = np.median(np.r_[rr, np.full(40, center)])
        return vals
    base_loss = np.zeros(len(d)); losses = {k:np.zeros(len(d)) for k in features}
    for f in np.unique(fold):
        tr = (fold!=f)&neg; va = (fold==f)&neg
        c = correction(parent, tr, va)
        base_loss[va] = abs(y[va]-np.maximum(0,p[va]+c[va]))
        for name, values in features.items():
            keys = np.array([f'{a}|{b}' for a,b in zip(parent,values)])
            cc = correction(keys, tr, va, c)
            losses[name][va] = abs(y[va]-np.maximum(0,p[va]+cc[va]))
    # Paired seller bootstrap, simultaneous standardized maximum over screened features.
    names = list(features); gains = np.column_stack([base_loss-losses[k] for k in names])
    codes, sellers = pd.factorize(d.seller_id.astype(str)); n = len(sellers)
    sums = np.column_stack([np.bincount(codes, weights=gains[:,j], minlength=n) for j in range(len(names))])
    counts = np.bincount(codes, minlength=n); rng = np.random.default_rng(241215)
    boot = np.empty((3000,len(names)))
    for i in range(0,3000,100):
        ix = rng.integers(0,n,size=(100,n)); boot[i:i+100] = sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    means = gains.mean(0); se = boot.std(0,ddof=1)
    q = np.quantile(np.max(abs((boot-means)/np.where(se>0,se,1)),axis=1),.95)
    rows = []
    for j,name in enumerate(names):
        rows.append({'feature':name,'gain_vs_calibrated_S8':means[j], 'simultaneous_low':means[j]-q*se[j],
                     'simultaneous_high':means[j]+q*se[j], 'fold_gains':[float(gains[fold==f,j].mean()) for f in np.unique(fold)]})
    rows.sort(key=lambda r:r['gain_vs_calibrated_S8'],reverse=True)
    report = {'scope':'exploratory non-nested calibration only; no claim of validated model improvement',
              'train_sha256':SHA, 'archive_sha256':hashlib.sha256(ARCH.read_bytes()).hexdigest(),
              'seed_bootstrap':241215,'bootstrap_replicates':3000,'pseudo_count':40,
              's8_mae':float(abs(residual).mean()), 'calibrated_mae_neg_only_global_denominator':float(base_loss.mean()),
              's8_neg_contribution':float(abs(residual[neg]).sum()/len(d)),
              'test_messages_missing':float(test.n_messages.isna().mean()),'results':rows}
    (OUT/'screen.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
