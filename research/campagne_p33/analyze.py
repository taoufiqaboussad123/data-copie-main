"""Descriptive P33 audit only. No model fitting or reserved partitions."""
from pathlib import Path
from itertools import combinations
import hashlib, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    start=time.perf_counter(); path=ROOT/'data/train.csv'; d=pd.read_csv(path)
    assert len(d)==5000 and d.id.is_unique
    info=json.loads((ROOT/'research/campagne_p22/run_info.json').read_text())
    assert sha(path)==info['train_sha256']
    with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],np.arange(len(d))) and np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        fold=z['fold'].copy(); p=z['s9'].copy()
    for f,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(np.flatnonzero(fold==f),np.sort(iv))
    y=d.discount.to_numpy(float); err=y-p; ae=abs(err); flex=d.price_firm.eq(0)
    assert np.isfinite(p).all()
    price=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
    engine=d.engine_l.where(d.engine_l<=10,d.engine_l/1000)
    version=d.version.fillna('').str.lower(); present=version.str.strip().ne('')
    pattern=r'(?<![\d.,])([0-6][.,]\d{1,2})(?!\d)(?!\s*kwh)'
    values=version.str.findall(pattern).map(lambda a:[float(v.replace(',','.')) for v in a if .6<=float(v.replace(',','.'))<=6.5])
    parsed=values.map(lambda a:a[0] if a else np.nan); comparable=parsed.notna()&engine.notna()
    eng_match=(parsed-engine).abs()<=.15
    doors= pd.to_numeric(version.str.extract(r'(?<![\d.])([23456])d\b',expand=False),errors='coerce')
    door_comp=doors.notna()&d.doors.notna(); door_match=doors.eq(d.doors)
    diesel=version.str.contains(r'(?<![a-z])(?:diesel|tdci|tdi|dci|hdi|cdi)(?![a-z])',regex=True)
    petrol=version.str.contains(r'(?<![a-z])(?:petrol|gasoline|tsi|tfsi|gdi|mpi)(?![a-z])',regex=True)
    fuel_comp=(diesel^petrol)&d.fuel.isin(['Diesel','Petrol'])
    fuel_match=(diesel&d.fuel.eq('Diesel'))|(petrol&d.fuel.eq('Petrol'))
    auto=version.str.contains(r'(?<![a-z])(?:auto|automatic|dsg|pdk|powershift|tronic|cvt|dct|egs)(?![a-z])',regex=True)
    manual=version.str.contains(r'(?<![a-z])manual(?![a-z])',regex=True)
    gear_comp=(auto^manual)&d.gearbox.isin(['Automatic','Manual'])
    gear_match=(auto&d.gearbox.eq('Automatic'))|(manual&d.gearbox.eq('Manual'))
    mismatch=(comparable&~eng_match)|(door_comp&~door_match)|(fuel_comp&~fuel_match)|(gear_comp&~gear_match)
    any_comp=comparable|door_comp|fuel_comp|gear_comp
    options=[c for c in d if c.startswith('opt_')]; o=d[options].astype(int)
    sig=o.astype(str).agg(''.join,axis=1); opt_count=o.sum(axis=1)
    # Counts of equipment signatures in the corresponding outer train, for description only.
    support=np.zeros(len(d),int); global_support=support.copy()
    keys=pd.Series(list(zip(d.make,d.model,sig)))
    for f in range(1,6):
        train=fold!=f; test=fold==f
        cnt=keys[train].value_counts(); gc=sig[train].value_counts()
        support[test]=keys[test].map(cnt).fillna(0).to_numpy(int)
        global_support[test]=sig[test].map(gc).fillna(0).to_numpy(int)
    # Fixed descriptive bins, no target-based threshold selection.
    relative_year=2018-d.reg_year
    high_price=price>=d.assign(_p=price).groupby(['make','model'])._p.transform('median')
    km_band=pd.cut(d.km,[-np.inf,30000,100000,np.inf],labels=['low','mid','high'])
    age_band=np.where(relative_year>=7,'older','recent')
    tech_band=np.where(engine>=2,'engine_ge_2','engine_lt_2')
    groups={
        'version':pd.Series(np.where(~present,'missing',np.where(~any_comp,'no_comparison',np.where(mismatch,'mismatch','consistent')))),
        'equipment_support':pd.Series(pd.cut(support,[-1,0,4,19,np.inf],labels=['0','1-4','5-19','20+'])),
        'equipment_global':pd.Series(pd.cut(global_support,[-1,0,4,19,np.inf],labels=['0','1-4','5-19','20+'])),
        'option_count':pd.Series(pd.cut(opt_count,[-1,3,7,11,16],labels=['0-3','4-7','8-11','12-16'])),
        'age_km_price':pd.Series(age_band)+'|'+km_band.astype('string').fillna('missing')+'|'+pd.Series(np.where(high_price,'high_price','low_price')),
        'engine_age_price':pd.Series(tech_band)+'|'+pd.Series(age_band)+'|'+pd.Series(np.where(high_price,'high_price','low_price')),
        'km':pd.Series(np.where(d.km.isna(),'missing','known')),
    }
    tail=ae[flex].__array__(); threshold=float(np.quantile(tail,.9)); top=flex&(ae>=threshold)
    rows=[]
    for typ,g in groups.items():
        for level in g.dropna().unique():
            mask=g.eq(level).fillna(False).to_numpy(bool)&flex.to_numpy()
            if not mask.any(): continue
            fm=[float(ae[mask&(fold==f)].mean()) if (mask&(fold==f)).any() else None for f in range(1,6)]
            rows.append(dict(group=typ,level=str(level),n=int(mask.sum()),mae=float(ae[mask].mean()),
                mean_signed=float(err[mask].mean()),median_signed=float(np.median(err[mask])),
                median_discount=float(np.median(y[mask])),median_prediction=float(np.median(p[mask])),
                tail_count=int((mask&top.to_numpy()).sum()),tail_rate=float(top.to_numpy()[mask].mean()),
                fold_mae=json.dumps(fm)))
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    pairs=[]
    for a,b in combinations(options,2):
        pairs.append(dict(a=a,b=b,both=int((o[a]&o[b]).sum()),a_n=int(o[a].sum()),b_n=int(o[b].sum()),
                          correlation=float(o[a].corr(o[b]))))
    pd.DataFrame(pairs).to_csv(OUT/'option_pairs.csv',index=False)
    byver=dict(present=int(present.sum()),missing=int((~present).sum()),distinct=int(d.version.nunique()),
        engine_parsed=int(parsed.notna().sum()),engine_multiple=int(values.map(len).gt(1).sum()),
        engine_comparable=int(comparable.sum()),engine_mismatch=int((comparable&~eng_match).sum()),
        door_comparable=int(door_comp.sum()),door_mismatch=int((door_comp&~door_match).sum()),
        fuel_comparable=int(fuel_comp.sum()),fuel_mismatch=int((fuel_comp&~fuel_match).sum()),
        gear_comparable=int(gear_comp.sum()),gear_mismatch=int((gear_comp&~gear_match).sum()),
        any_comparable=int(any_comp.sum()),any_mismatch=int(mismatch.sum()))
    sig_counts=sig.value_counts(); sc=support[flex.to_numpy()]
    worst=np.argsort(ae)[-int(.05*len(d)):]
    result=dict(train_sha256=sha(path),oof_sha256=sha(ROOT/'research/campagne_p31/oof_aligned.npz'),
        rows=len(d),seed=220319,s9_mae=float(ae.mean()),flex_mae=float(ae[flex].mean()),
        flex_tail_threshold=threshold,version=byver,options=dict(columns=len(options),
        distinct_patterns=len(sig_counts),singleton_patterns=int(sig_counts.eq(1).sum()),
        flex_unseen_model_pattern=int((sc==0).sum()),flex_unseen_global_pattern=int((global_support[flex.to_numpy()]==0).sum())),
        tail_all=dict(n=len(worst),median_discount=float(np.median(y[worst])),median_prediction=float(np.median(p[worst])),
            share_underestimated=float((err[worst]>0).mean()),share_flex=float(flex.iloc[worst].mean())),
        seconds=time.perf_counter()-start)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
