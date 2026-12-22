"""P32: nested economic CatBoost. Run through launch.py for the hard time limit."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '4' if k == 'OMP_NUM_THREADS' else '1'
from pathlib import Path
import hashlib, json, sys, time
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, train_test_split
from research.campagne_p22 import run as economic
from research.campagne_p25 import run as hgb
from research.campagne_01 import validation as val
from kit.research_missingness_local_20261213 import HGB_PARAMS, RESIDUAL_PARAMS
from kit.data import DATA

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
CONFIGS=[(4,.05,5),(6,.03,5),(6,.05,10),(8,.03,10)]
FIXED=(6,.05,5)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def features(tr,q,seed):
    q=q.copy(); q['discount']=np.nan
    a,b,_=economic.features(tr,q,seed)
    assert 'discount' not in a and 'n_messages' not in a
    assert not any('n_messages' in str(c).lower() for c in a.columns)
    assert list(a.columns)==list(b.columns)
    return a.replace([np.inf,-np.inf],np.nan),b.replace([np.inf,-np.inf],np.nan)

def native(a,b):
    a=a.copy(); b=b.copy()
    cats=list(a.select_dtypes(include=['object','string','category']).columns)
    for c in cats:
        a[c]=a[c].astype('string').fillna('__MISSING__').astype(str)
        b[c]=b[c].astype('string').fillna('__MISSING__').astype(str)
    return a,b,cats

def cat(a,b,y,firm,train_flex,cfg,seed,kind):
    depth,lr,l2=cfg
    model=CatBoostRegressor(loss_function='MAE',iterations=500,depth=depth,
        learning_rate=lr,l2_leaf_reg=l2,random_seed=seed,thread_count=4,
        max_ctr_complexity=1,verbose=False,allow_writing_files=False)
    if kind=='native':
        x,v,cats=native(a,b)
        model.fit(x.loc[train_flex],y[train_flex],cat_features=cats)
        p=model.predict(v)
    else:
        x,v=hgb.dense(a,b,10)
        model.fit(x[train_flex],y[train_flex]); p=model.predict(v)
    p=np.maximum(0,p); p[firm]=0
    return p

def fit_hgb(a,b,y,firm,flex,seed):
    x,v=hgb.dense(a,b,10)
    m=HistGradientBoostingRegressor(**dict(HGB_PARAMS,random_state=seed)).fit(x[flex],y[flex])
    p=np.maximum(0,m.predict(v)); p[firm]=0; return p

def residual(tr,q,seed,cfg,base,kind='native'):
    # Rebuild every auxiliary inside each residual-training fold.
    flex=np.flatnonzero(tr.price_firm.to_numpy()==0); parts=[]
    for j,(ia,ib) in enumerate(KFold(3,shuffle=True,random_state=seed+707).split(flex)):
        it,iv=flex[ia],flex[ib]; ti=tr.iloc[it]; qi=tr.iloc[iv].copy()
        a,b=features(ti,qi,seed+100+j)
        p=cat(a,b,ti.discount.to_numpy(float),np.zeros(len(qi),bool),np.ones(len(ti),bool),cfg,seed+j,kind)
        meta=b[val.cols].copy(); meta['base_oof_prediction']=p; meta.index=iv; parts.append(meta)
    x=pd.concat(parts).sort_index(); assert np.array_equal(x.index.to_numpy(),flex)
    m=HistGradientBoostingRegressor(**dict(RESIDUAL_PARAMS,random_state=seed)).fit(
        x,tr.discount.to_numpy(float)[flex]-x.base_oof_prediction.to_numpy())
    # val.cols are deterministic columns of the same economic representation.
    return m

def correct(m,b,base,firm):
    v=b[val.cols].copy(); v['base_oof_prediction']=base
    p=base.copy(); mask=~firm
    p[mask]=np.maximum(0,base[mask]+m.predict(v.loc[mask])); return p

def pilot(d):
    t=time.perf_counter(); it,_=next(KFold(5,shuffle=True,random_state=220319).split(d))
    ia,ib=train_test_split(it,test_size=.2,random_state=320001)
    tr=d.iloc[ia].reset_index(drop=True); q=d.iloc[ib].reset_index(drop=True)
    s=time.perf_counter(); a,b=features(tr,q,320001); ft=time.perf_counter()-s
    y=tr.discount.to_numpy(float); flex=tr.price_firm.to_numpy()==0; firm=q.price_firm.to_numpy()==1
    s=time.perf_counter(); p=cat(a,b,y,firm,flex,FIXED,320001,'native'); ct=time.perf_counter()-s
    s=time.perf_counter(); cat(a,b,y,firm,flex,FIXED,320001,'onehot'); ot=time.perf_counter()-s
    s=time.perf_counter(); fit_hgb(a,b,y,firm,flex,320001); ht=time.perf_counter()-s
    s=time.perf_counter(); m=residual(tr,q,320001,FIXED,p); cp=correct(m,b,p,firm); rt=time.perf_counter()-s
    truth=q.discount.to_numpy(float); gain=float((abs(truth-p)-abs(truth-cp)).mean())
    elapsed=time.perf_counter()-t
    # Conservative size and runtime margin. Each outer fold uses 2 inner feature
    # bundles, one outer bundle, 2*len(configs) native fits and 2 final fits.
    remaining=1500-elapsed
    def estimate(ncfg,with_res):
        return 5*1.5*(3*ft+2*ncfg*ct+ct+ot+ht+(rt if with_res else 0))
    configs=CONFIGS.copy(); use_res=gain>=.02
    if estimate(len(configs),use_res)>remaining*.85: configs=[CONFIGS[2],CONFIGS[0]]
    if estimate(len(configs),use_res)>remaining*.85: use_res=False
    if estimate(len(configs),use_res)>remaining*.85: configs=[CONFIGS[2]]
    projected=estimate(len(configs),use_res)
    result=dict(seconds=elapsed,feature_seconds=ft,native_seconds=ct,onehot_seconds=ot,hgb_seconds=ht,
        residual_seconds=rt,internal_mae=float(abs(truth-p).mean()),internal_corrected_mae=float(abs(truth-cp).mean()),
        residual_gain=gain,configs=configs,use_residual=use_res,projected_seconds=projected,
        go=bool(projected<remaining*.9),seed=320001)
    write('pilot.json',result); print('PILOT',json.dumps(result),flush=True)

def full(d):
    gate=json.loads((OUT/'pilot.json').read_text()); assert gate['go']
    configs=[tuple(x) for x in gate['configs']]; records=[]
    assert not list(OUT.glob('fold_*.npz'))
    for fold,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        t=time.perf_counter(); tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        y=tr.discount.to_numpy(float); flex=tr.price_firm.to_numpy()==0; firm=q.price_firm.to_numpy()==1
        losses={cfg:[] for cfg in configs}
        for j,(ia,ib) in enumerate(KFold(2,shuffle=True,random_state=320000+fold).split(tr)):
            ti=tr.iloc[ia]; qi=tr.iloc[ib].copy(); a,b=features(ti,qi,320000+100*fold+j)
            for cfg in configs:
                pred=cat(a,b,ti.discount.to_numpy(float),qi.price_firm.to_numpy()==1,
                    ti.price_firm.to_numpy()==0,cfg,320000+100*fold+j,'native')
                losses[cfg].extend(abs(d.discount.to_numpy(float)[it[ib]]-pred).tolist())
        chosen=min(configs,key=lambda c:(np.mean(losses[c]),configs.index(c)))
        a,b=features(tr,q,320000+fold)
        nativep=cat(a,b,y,firm,flex,chosen,320000+fold,'native')
        one=cat(a,b,y,firm,flex,chosen,320000+fold,'onehot')
        hp=fit_hgb(a,b,y,firm,flex,320000+fold)
        with np.load(ROOT/f'research/campagne_p22/fold_{fold}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); s9=.75*z['s8']+.25*z['shared']
        preds=dict(s9=s9,hgb=hp,cat_onehot=one,cat_native=nativep,
            blend75=.75*s9+.25*nativep,blend50=.5*s9+.5*nativep)
        if gate['use_residual']:
            m=residual(tr,q,320000+fold,chosen,nativep)
            preds['cat_corrected']=correct(m,b,nativep,firm)
        assert all(np.isfinite(v).all() for v in preds.values())
        np.savez_compressed(OUT/f'fold_{fold}.npz',idx=iv,**preds)
        records.append(dict(fold=fold,chosen=chosen,inner_mae={str(c):float(np.mean(v)) for c,v in losses.items()},
                            seconds=time.perf_counter()-t,rare_models=tr.groupby(['make','model']).size().to_dict().__len__()))
        write('progress.json',records); print('FOLD',fold,'seconds',round(records[-1]['seconds'],2),'config',chosen,flush=True)
    write('run_info.json',dict(seed=220319,train_sha256=sha(DATA/'train.csv'),script_sha256=sha(Path(__file__)),
        protocol_sha256=sha(OUT/'PROTOCOLE.md'),pilot_sha256=sha(OUT/'pilot.json'),records=records,reserved_seeds_used=[]))

if __name__=='__main__':
    assert sha(DATA/'train.csv')==economic.TRAIN_SHA
    d=pd.read_csv(DATA/'train.csv'); assert len(d)==5000 and d.id.is_unique
    if sys.argv[1]=='pilot':
        if (OUT/'pilot.json').exists(): raise FileExistsError('pilot already exists')
        pilot(d)
    else: full(d)
