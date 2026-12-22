"""Additional descriptive checks; no models are fitted."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
d=pd.read_csv(ROOT/'data/train.csv')
with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['id'],d.id.to_numpy(dtype=str)); p=z['s9']; fold=z['fold']
y=d.discount.to_numpy(float); err=y-p; ae=abs(err); flex=d.price_firm.eq(0).to_numpy()
v=d.version.fillna('').str.lower()
engine=d.engine_l.where(d.engine_l<=10,d.engine_l/1000)
price=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
parsed=pd.to_numeric(v.str.extract(r'(?<![\d.,])([0-6][.,]\d{1,2})(?!\d)(?!\s*kwh)',expand=False).str.replace(',','.',regex=False))
parsed=parsed.where(parsed.between(.6,6.5)); doors=pd.to_numeric(v.str.extract(r'(?<![\d.])([23456])d\b',expand=False))
auto=v.str.contains(r'(?<![a-z])(?:auto|automatic|dsg|pdk|powershift|tronic|cvt|dct|egs)(?![a-z])')
manual=v.str.contains(r'(?<![a-z])manual(?![a-z])')
diesel=v.str.contains(r'(?<![a-z])(?:diesel|tdci|tdi|dci|hdi|cdi)(?![a-z])')
petrol=v.str.contains(r'(?<![a-z])(?:petrol|gasoline|tsi|tfsi|gdi|mpi)(?![a-z])')
checks={
 'engine':(parsed.notna(),(parsed-engine).abs()>.15),
 'doors':(doors.notna()&d.doors.notna(),doors.ne(d.doors)),
 'gear':((auto^manual)&d.gearbox.isin(['Automatic','Manual']),~((auto&d.gearbox.eq('Automatic'))|(manual&d.gearbox.eq('Manual')))),
 'fuel':((diesel^petrol)&d.fuel.isin(['Diesel','Petrol']),~((diesel&d.fuel.eq('Diesel'))|(petrol&d.fuel.eq('Petrol'))))}
def stat(mask):
    mask=np.asarray(mask,bool)&flex
    return dict(n=int(mask.sum()),mae=float(ae[mask].mean()) if mask.any() else None,
        median_residual=float(np.median(err[mask])) if mask.any() else None)
consistency={k:dict(comparable=int(c.sum()),mismatch=int((c&m).sum()),
    mismatch_flex=stat(c&m),match_flex=stat(c&~m)) for k,(c,m) in checks.items()}
price_bins=pd.qcut(price,4,labels=False,duplicates='drop')
strata_check=pd.Series(list(zip(d.reg_year.le(2011),price_bins,d.km.isna(),d.seller_type)))
for key,(comp,bad) in checks.items():
    eligible=np.asarray(comp,bool)&flex; bad=np.asarray(bad,bool)
    def compare(eligible):
        vals=[]
        for _,ix in strata_check[eligible].groupby(strata_check[eligible]).groups.items():
            ix=np.asarray(ix); a=ix[bad[ix]]; b=ix[~bad[ix]]
            if min(len(a),len(b))<5: continue
            vals.append((len(a)*len(b)/(len(a)+len(b)),float(ae[a].mean()-ae[b].mean()),len(a)+len(b)))
        if not vals: return None
        return dict(strata=len(vals),rows=sum(v[2] for v in vals),
            mae_difference=float(np.average([v[1] for v in vals],weights=[v[0] for v in vals])))
    consistency[key]['adjusted_mismatch_minus_match']=compare(eligible)
    consistency[key]['folds']=[compare(eligible&(fold==f)) for f in range(1,6)]
opts=[c for c in d if c.startswith('opt_')]; count=d[opts].sum(axis=1)
age=d.reg_year.le(2011).astype(int); seller=d.seller_type
pair_tests=[('opt_limiteur_vitesse','opt_regulateur_vitesse'),('opt_abs','opt_esp'),
            ('opt_bluetooth','opt_gps')]
pair_results={}
for a,b in pair_tests:
    both=(d[a].eq(1)&d[b].eq(1)).to_numpy(); strata=pd.Series(list(zip(count,age,seller)))
    def adjusted(allowed):
        values=[]
        for _,ix in strata[allowed].groupby(strata[allowed]).groups.items():
            ix=np.asarray(ix); x=ix[both[ix]]; z=ix[~both[ix]]
            if min(len(x),len(z))<5: continue
            weight=len(x)*len(z)/(len(x)+len(z))
            values.append((weight,float(np.median(err[x])-np.median(err[z])),len(x)+len(z)))
        if not values: return None
        return dict(strata=len(values),rows=sum(x[2] for x in values),
            median_residual_difference=float(np.average([x[1] for x in values],weights=[x[0] for x in values])))
    pair_results[a+'+'+b]=dict(both=stat(both),other=stat(~both),
        adjusted=adjusted(flex),folds=[adjusted(flex&(fold==f)) for f in range(1,6)])
# Relative price per litre compared to same make/model, using only inputs for description.
per_l=price/engine.replace(0,np.nan)
ref=pd.DataFrame({'make':d.make,'model':d.model,'v':per_l}).groupby(['make','model']).v.transform('median')
ratio=per_l/ref; km_rate=d.km/(2019-d.reg_year).clip(lower=1)
support=d.groupby(['make','model']).make.transform('size')>=10
cells={}
for old in (True,False):
    for high in (True,False):
        for intense in (True,False):
            mask=flex&support&d.km.notna()&d.reg_year.le(2011).eq(old)&ratio.ge(1).eq(high)&km_rate.ge(15000).eq(intense)
            cells[f'old={old},ratio_high={high},km_rate_high={intense}']=stat(mask)
result=dict(consistency=consistency,equipment_pairs=pair_results,technical_cells=cells,
    notes=['Groups descriptive, not fitted models. Price per litre relative to full-data make/model median for exploration only.',
        'Annual km proxy = km/(2019-reg_year), not actual time since registration. Pair differences are weighted differences of median signed errors within count, age and seller strata with >=5 per side.'])
(OUT/'supplement.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
