"""Fold-local hierarchical target medians, in addition to the common one-hot."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

def keys(d):
    s=lambda col:d[col].astype('string').fillna('__NA__').astype(str).to_numpy()
    make=s('make'); model=np.array([a+'|'+b for a,b in zip(make,s('model'))])
    st=s('seller_type'); photo=(d.n_photos.to_numpy()//3).astype(str)
    join=lambda *a:np.array(['|'.join(map(str,x)) for x in zip(*a)])
    return {'make':make,'model':model,'model_year':join(model,s('reg_year')),
            'version':join(model,s('version')),'make_fuel':join(make,s('fuel')),
            'make_engine':join(make,s('engine_l')),'seller_type':st,
            'seller_photo_firm':join(st,photo,s('price_firm')),'city':s('city'),
            'body':s('body_type'),'service':s('service_history'),'gearbox':s('gearbox')}

PARENT={'make':None,'model':'make','model_year':'model','version':'model','make_fuel':'make',
        'make_engine':'make','seller_type':None,'seller_photo_firm':'seller_type','city':None,
        'body':None,'service':None,'gearbox':None}

def apply(train, query, y):
    kt=keys(train); kq=keys(query); prior=float(np.median(y)); out={}
    for name,parent in PARENT.items():
        stats=pd.DataFrame({'k':kt[name],'y':y}).groupby('k').y.agg(['median','size'])
        med=pd.Series(kq[name]).map(stats['median']).to_numpy(float)
        n=pd.Series(kq[name]).map(stats['size']).fillna(0).to_numpy(float)
        base=np.full(len(query),prior) if parent is None else out[parent]
        out[name]=(n*np.nan_to_num(med)+20*base)/(n+20)
    return np.column_stack(list(out.values()))

def crossfit(train,query,y,seed):
    """Exclude each training row's target; only flexible training rows fit encoders."""
    oof=np.full((len(train),len(PARENT)),np.nan)
    for ia,ib in KFold(5,shuffle=True,random_state=seed).split(train):
        oof[ib]=apply(train.iloc[ia],train.iloc[ib],y[ia])
    assert np.isfinite(oof).all()
    return oof,apply(train,query,y)
