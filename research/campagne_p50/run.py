"""Évaluation économique et remise des représentations P50."""
from research.campagne_p44.run import ROOT, CPU
from .text_features import blocks
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from research.campagne_p46.run import adaptive

OUT=Path(__file__).resolve().parent
MODES=('base','trigrams','terms','technical')


def price(d):
    return d.price_mad.where(d.price_mad>=1000,d.price_mad*1000).to_numpy(float)


def structured(d,discount):
    num=['reg_year','km','engine_l','fiscal_power','seats','doors']
    cat=['make','model','fuel','gearbox','body_type','color','origin','first_owner','service_history']
    if discount:
        num+=['n_photos','seller_n_ads','seller_since_months','desc_length','title_length','price_firm']
        cat+=['seller_type','city']
    num += [c for c in d if c.startswith('opt_')]
    x=d[num+cat].copy().reset_index(drop=True)
    x['engine_l']=x.engine_l.where(x.engine_l<=10,x.engine_l/1000)
    x['version_missing']=d.version.isna().to_numpy(float)
    x['version_length']=d.version.fillna('').astype(str).str.len().to_numpy(float)
    if discount: x['display_price']=np.log(price(d))
    for c in cat: x[c]=x[c].fillna('__NA__').astype(str)
    return x


def encode(tr,q):
    cat=list(tr.select_dtypes(include=['object','string','category']).columns)
    num=[c for c in tr if c not in cat]
    prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
          StandardScaler()),num),('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=15,
          sparse_output=False),cat)],sparse_threshold=0)
    return prep.fit_transform(tr),prep.transform(q)


def tech_encode(tr,q):
    tr,q=tr.copy().reset_index(drop=True),q.copy().reset_index(drop=True)
    for c in tr:
        if not pd.api.types.is_numeric_dtype(tr[c]):
            tr[c]=tr[c].fillna('__NA__').astype(str)
            q[c]=q[c].fillna('__NA__').astype(str)
    return encode(tr,q)


def main():
    start=time.perf_counter(); deadline=start+820
    assert json.loads((OUT/'diagnostic.json').read_text())['go']
    d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
    with np.load(ROOT/'research/campagne_p47/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id)
        fold=z['fold'].copy(); s11=z['s11'].copy(); s9=z['s9'].copy()
    pred={k:np.empty(len(d)) for k in MODES}
    net={k:np.empty(len(d)) for k in MODES}
    with threadpool_limits(limits=1):
        for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
            assert np.array_equal(np.flatnonzero(fold==j),iv)
            tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
            y=tr.discount.to_numpy(float)
            target_net=np.log(price(tr)*(1-y/100))
            text,tech=blocks(tr,q)
            text['technical']=tech_encode(*tech)
            for target in ('net','discount'):
                a,b=encode(structured(tr,target=='discount'),structured(q,target=='discount'))
                for mode in MODES:
                    if time.perf_counter()>deadline: raise TimeoutError('Budget P50')
                    aa,bb=(a,b) if mode=='base' else (np.column_stack((a,text[mode][0])),
                                                       np.column_stack((b,text[mode][1])))
                    if target=='net':
                        model=Ridge(alpha=10,solver='lsqr',tol=1e-6).fit(aa,target_net)
                        net[mode][iv]=model.predict(bb)
                    else:
                        flex=tr.price_firm.eq(0).to_numpy()
                        model=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=150,
                            max_leaf_nodes=15,min_samples_leaf=25,learning_rate=.05,random_state=500000+j)
                        model.fit(aa[flex],y[flex])
                        p=np.clip(model.predict(bb),0,100)
                        p[q.price_firm.eq(1).to_numpy()]=s11[iv][q.price_firm.eq(1).to_numpy()]
                        pred[mode][iv]=p
            np.savez_compressed(OUT/f'fold_{j}.npz',idx=iv,**{f'discount_{k}':v[iv] for k,v in pred.items()},
                                **{f'net_{k}':v[iv] for k,v in net.items()})
            print('pli',j,'secondes',round(time.perf_counter()-start,1),flush=True)
    y=d.discount.to_numpy(float); truth_net=np.log(price(d)*(1-y/100))
    flex=d.price_firm.eq(0).to_numpy()
    blended={k:np.where(flex,np.clip(s11+.25*(p-pred['base']),0,100),s11) for k,p in pred.items() if k!='base'}
    losses={'s11':abs(y-s11),**{k:abs(y-v) for k,v in blended.items()}}
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels)
    counts=np.bincount(codes,minlength=ng); rng=np.random.default_rng(500050)
    comparisons={}
    for k in blended:
        gain=losses['s11']-losses[k]; sums=np.bincount(codes,weights=gain,minlength=ng)
        draws=[]
        for _ in range(100):
            ix=rng.integers(0,ng,size=(50,ng)); draws.extend(sums[ix].sum(1)/counts[ix].sum(1))
        comparisons[k]=dict(gain=float(gain.mean()),fold_gain=[float(gain[fold==j].mean()) for j in range(1,6)],
                            seller_ci95=np.quantile(draws,[.025,.975]).tolist())
    result=dict(net_log_mae={k:float(abs(v-truth_net).mean()) for k,v in net.items()},
        discount_direct_mae={k:float(abs(v-y).mean()) for k,v in pred.items()},
        s11_adjusted_mae={k:float(v.mean()) for k,v in losses.items()},comparisons=comparisons,
        seconds=time.perf_counter()-start,cpu_limit=CPU[1],confirmation_seeds_used=[])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),fold=fold,s11=s11,s9=s9,
                        **{f'discount_{k}':v for k,v in pred.items()},**{f'net_{k}':v for k,v in net.items()},
                        **{f'adjusted_{k}':v for k,v in blended.items()})
    print(json.dumps(result),flush=True)


if __name__=='__main__': main()
