"""Exploratory conditional MAE-gradient associations, no predictive training.

Coarse prediction strata do not fully control for the base prediction. Seller
cluster multiplier intervals account for screening within this fixed family,
not for reuse of historical development data or model fitting uncertainty.
"""
from pathlib import Path
import hashlib, json, re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def main():
    path = ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d = pd.read_csv(path)
    with np.load(ROOT/'research/campagne_p21/p21a_fixed_oof.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],np.arange(len(d)))
        p, fold = z['A_D_50_50'].copy(), z['fold'].copy()
    take = d.price_firm.eq(0).to_numpy(); d = d.loc[take].reset_index(drop=True); p=p[take]; fold=fold[take]
    r = d.discount.to_numpy(float)-p; sign = np.sign(r)
    strata = pd.Series([f'{a}|{int(b)}|{c}' for a,b,c in zip(d.seller_type,d.km.isna(),np.digitize(p,[.3,1.5,4,8,12,20]))])
    fields = {}
    numeric = ['reg_year','km','engine_l','fiscal_power','price_mad','seller_n_ads','seller_since_months',
               'n_photos','title_length','desc_length','post_month','ad_weekday','ad_hour','lat','lon','seats','doors','phone_verified','first_owner']
    for col in numeric:
        s = pd.to_numeric(d[col],errors='coerce')
        fields[col] = s.rank(pct=True).fillna(.5).to_numpy()
        if s.isna().sum() >= 50: fields[col+'__missing'] = s.isna().to_numpy(float)
    for col in [c for c in d if c.startswith('opt_')] + ['make','fuel','gearbox','body_type','origin','service_history','city','color']:
        for value, count in d[col].fillna('__NA__').value_counts().items():
            if 50 <= count <= len(d)-50: fields[f'{col}={value}'] = d[col].fillna('__NA__').eq(value).to_numpy(float)
    # A small fixed set of version terms, including power and body hints.
    text = d.version.fillna('').astype(str).str.lower()
    for term in ['sport','lux','nav','auto','hatch','tourer','dsg','cvt','tdi','hdi','dci','awd','4x4','manual','edition','style','line']:
        fields['version:'+term] = text.str.contains(term,regex=False).to_numpy(float)
    fields['version:has_power'] = text.str.contains(r'\d+\s*(?:bhp|hp|ps|kw)',regex=True).to_numpy(float)
    # Center both the sign and each feature within coarse, predeclared strata.
    sy = pd.Series(sign); sy = (sy-sy.groupby(strata).transform('mean')).to_numpy()
    names=[]; contributions=[]; fold_means=[]
    for name, values in fields.items():
        x = pd.Series(values,dtype=float); x = (x-x.groupby(strata).transform('mean')).to_numpy()
        scale = np.sqrt(np.mean(x*x))
        if scale < 1e-8: continue
        v = sy*x/scale
        names.append(name); contributions.append(v); fold_means.append([float(v[fold==f].mean()) for f in np.unique(fold)])
    V=np.column_stack(contributions); mu=V.mean(0)
    codes, sellers=pd.factorize(d.seller_id.astype(str)); ns=len(sellers)
    cluster=np.column_stack([np.bincount(codes,weights=V[:,j]-mu[j],minlength=ns) for j in range(len(names))])
    se=np.sqrt((cluster**2).sum(0))/len(d)
    rng=np.random.default_rng(241218); maxima=[]
    for _ in range(20):
        w=rng.choice([-1.,1.],size=(100,ns)); draws=(w@cluster)/len(d)
        maxima.extend(np.max(abs(draws/np.where(se>0,se,1)),axis=1))
    q=float(np.quantile(maxima,.95)); rows=[]
    for j,name in enumerate(names):
        rows.append({'feature':name,'association':float(mu[j]),'cluster_se':float(se[j]),
            'simultaneous_ci95':[float(mu[j]-q*se[j]),float(mu[j]+q*se[j])],
            'fold_associations':fold_means[j]})
    rows.sort(key=lambda z:abs(z['association'])/max(z['cluster_se'],1e-12),reverse=True)
    report={'scope':'exploratory conditional sign associations, not model gains or causal effects',
            'n':len(d),'features':len(rows),'bootstrap_draws':2000,'max_t_critical':q,'results':rows}
    (OUT/'conditional_signs.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({**{k:v for k,v in report.items() if k!='results'},'top':rows[:12]},indent=2))

if __name__ == '__main__': main()
