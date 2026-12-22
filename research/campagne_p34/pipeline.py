"""Nested S8 branch A with fixed technical representations."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4' if k=='OMP_NUM_THREADS' else '1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from lightgbm import LGBMRegressor
from kit.research_four_hypotheses import price_model_features, lgb_frame
from kit.research_missingness_local_20261213 import HGB_PARAMS, prep_dense
from research.campagne_01 import validation as val
from research.campagne_p20 import run_p20a as pa
from research.campagne_01.distribution import inner_splits
from research.campagne_p34.technical import extract, TECH, COH

SEED=170319

def price_predict(tr,q,seed):
    def design(d):
        x=price_model_features(d); t=extract(d)
        for c in TECH+COH: x[c]=t[c].to_numpy()
        assert 'price_mad' not in x and 'discount' not in x and not any('n_messages' in c for c in x)
        return x
    a,b,cats=lgb_frame(design(tr),design(q))
    m=LGBMRegressor(objective='regression_l1',n_estimators=350,num_leaves=20,learning_rate=.03,
        min_child_samples=35,reg_lambda=5,verbosity=-1,n_jobs=4,random_state=seed)
    m.fit(a,np.log1p(tr.price_mad.to_numpy(float)),categorical_feature=cats)
    return m.predict(b)

def enriched_gap(tr,q,seed,inside):
    tr=val.normalized(tr,'deux'); q=val.normalized(q,'deux')
    splits=KFold(3 if inside else 5,shuffle=True,random_state=seed if inside else seed+37).split(tr)
    oof=np.full(len(tr),np.nan); ext=[]
    for j,(ia,ib) in enumerate(splits):
        s=seed+31*j+1 if inside else seed+j+1
        # Predict held-out and query rows in the same fit.
        query=pd.concat([tr.iloc[ib],q],ignore_index=True)
        p=price_predict(tr.iloc[ia],query,s); oof[ib]=p[:len(ib)]; ext.append(p[len(ib):])
    return np.log1p(tr.price_mad.to_numpy(float))-oof, np.log1p(q.price_mad.to_numpy(float))-np.mean(ext,axis=0)

def features(tr,q,seed,inside):
    q=q.copy(); q['discount']=np.nan
    x,v=val.features(tr,q,'deux',seed,False,inside)
    (a,b,g),(aq,bq,gq),_=pa.ridge_components(tr,q,seed+37,3 if inside else 5)
    x=pa.attach(x,a,b,g,'S5_A_plus_B'); v=pa.attach(v,aq,bq,gq,'S5_A_plus_B')
    t,u=extract(tr),extract(q)
    assert not any('n_messages' in c for c in x)
    gx,gv=enriched_gap(tr,q,seed,inside)
    actual=np.log1p(val.normalized(tr,'deux').price_mad.to_numpy(float))
    base_loss=float(abs(x.market_log_price_gap_oof.to_numpy()).mean())
    new_loss=float(abs(gx).mean()); use=new_loss<base_loss
    ex=x.copy(); ev=v.copy()
    if use: ex['market_log_price_gap_oof']=gx; ev['market_log_price_gap_oof']=gv
    qprice=np.log1p(val.normalized(q,'deux').price_mad.to_numpy(float))
    diag=dict(use_enriched=bool(use),train_logprice_mae_base=base_loss,train_logprice_mae_enriched=new_loss,
        query_gap_base=v.market_log_price_gap_oof.to_numpy(float),query_gap_enriched=gv,query_logprice=qprice)
    return x,v,ex,ev,t,u,diag

def bundle(tr,q,fold):
    x,v,ex,ev,t,u,diag=features(tr,q,SEED+100*fold,False)
    flex=np.flatnonzero(tr.price_firm.to_numpy()==0); subs=[]; gates=[]
    for j,(ia,ib) in enumerate(inner_splits(tr.iloc[flex],SEED+707+fold,False,3)):
        ti=tr.iloc[flex[ia]].copy(); hi=tr.iloc[flex[ib]].copy(); hi['discount']=np.nan
        a,b,ea,eb,tt,uu,dd=features(ti,hi,SEED+10000*fold+j,True)
        subs.append((a,b,ea,eb,tt,uu,ti.discount.to_numpy(float),flex[ib]))
        gates.append({k:dd[k] for k in ('use_enriched','train_logprice_mae_base','train_logprice_mae_enriched')})
    return dict(x=x,v=v,ex=ex,ev=ev,t=t,u=u,diag=diag,subs=subs,flex=flex,
                y=tr.discount.to_numpy(float),firm=q.price_firm.to_numpy()==1,fold=fold,gates=gates)

def augment(x,t,mode):
    cols=TECH if mode=='tech' else COH if mode=='coh' else TECH+COH if mode in ('joint','aux') else []
    a=x.copy()
    for c in cols: a[c]=t[c].to_numpy()
    return a

def fit(b,mode):
    f=b['fold']; x,v=(b['ex'],b['ev']) if mode=='aux' else (b['x'],b['v'])
    x,v=augment(x,b['t'],mode),augment(v,b['u'],mode)
    a,c=prep_dense(x,v); flex=b['flex']; y=b['y']
    m=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+f)).fit(a[flex],y[flex])
    base=np.maximum(0,m.predict(c)); base[b['firm']]=0.; parts=[]
    for j,(xx,vv,ex,ev,tt,uu,yy,idx) in enumerate(b['subs']):
        xx,vv=(ex,ev) if mode=='aux' else (xx,vv)
        xx,vv=augment(xx,tt,mode),augment(vv,uu,mode)
        aa,bb=prep_dense(xx,vv)
        mi=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=SEED+f*1000+j)).fit(aa,yy)
        meta=vv[val.cols].copy(); meta['base_oof_prediction']=np.maximum(0,mi.predict(bb)); meta.index=idx; parts.append(meta)
    meta=pd.concat(parts).sort_index(); assert np.array_equal(meta.index.to_numpy(),flex)
    return val.correction(meta,v,y[flex],base,SEED+f)
