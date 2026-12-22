"""P38 — comparaison factorielle directe, sans modèles auxiliaires."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
os.environ['OMP_NUM_THREADS']='4'
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
START=time.perf_counter()
DEADLINE=START+525  # réserve pour le pilote déjà exécuté
BASE=['reg_year','logprice','km','engine_l','n_photos','seller_type','city','service_history','km_missing']
KINDS=('hgb','lgb','cat')
CAP={'hgb':(150,300),'lgb':(200,400),'cat':(200,400)}
REPS=('base','full')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,x):
    (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def check():
    if time.perf_counter()>DEADLINE: raise TimeoutError('Budget P38 atteint')
def clean(d):
    d=d.copy()
    d.price_mad=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
    d.engine_l=d.engine_l.where(d.engine_l<=10,d.engine_l/1000)
    assert (d.price_mad>0).all() and (d.engine_l>0).all()
    for c in d.select_dtypes(exclude=np.number):
        d[c]=d[c].astype('string').str.strip().str.replace(r'\s+',' ',regex=True).fillna('__MISSING__').astype(str)
    d['logprice']=np.log(d.price_mad)
    d['km_missing']=d.km.isna().astype(float)
    return d

def relative(ref,q):
    yr=ref.reg_year.clip(lower=2002)
    lp=np.log(ref.price_mad); med=lp.groupby(yr).median()
    u=lp-yr.map(med)
    tab=pd.DataFrame(dict(make=ref.make,model=ref.model,u=u)).groupby(['make','model']).u.agg(['size','median'])
    v=tab.reindex(pd.MultiIndex.from_frame(q[['make','model']]))
    uq=np.log(q.price_mad).to_numpy()-q.reg_year.clip(lower=2002).map(med).fillna(float(lp.median())).to_numpy()
    return uq-np.where(v['size'].fillna(0).to_numpy()>=5,v['median'].fillna(0).to_numpy(),0.)

def cross_z(tr,q,blocks):
    z=np.full(len(tr),np.nan)
    for b in np.unique(blocks):
        held=blocks==b
        z[held]=relative(tr.iloc[np.flatnonzero(~held)],tr.iloc[np.flatnonzero(held)])
    assert np.isfinite(z).all()
    return z,relative(tr,q)

class Encoding:
    """Même regroupement catégoriel train-only pour les trois estimateurs."""
    def fit(self,d):
        self.cats=list(d.select_dtypes(exclude=np.number).columns)
        self.maps={}
        for c in self.cats:
            s=d[c].value_counts()
            levels=sorted([(str(k),int(v)) for k,v in s.items() if v>=2 and k!='__MISSING__'],
                          key=lambda x:(-x[1],x[0]))[:200]
            self.maps[c]={k:str(i+2) for i,(k,_) in enumerate(levels)}
        return self
    def transform(self,d,kind):
        x=d.copy()
        for c in (c for c in self.cats if c in x):
            s=x[c].map(self.maps[c]).fillna('0')
            s=s.where(x[c]!='__MISSING__','1')
            x[c]=s if kind=='cat' else s.astype(float)
        return x.reset_index(drop=True)

def prepare(tr,q,blocks):
    z,zq=cross_z(tr,q,blocks)
    cols=[c for c in tr.columns if c not in ('id','discount')]
    assert not any('n_messages' in c for c in cols)
    a=tr[cols].copy(); b=q[cols].copy()
    a['relative']=z; b['relative']=zq
    flex=tr.price_firm.eq(0).to_numpy()
    a=a.iloc[np.flatnonzero(flex)]
    enc=Encoding().fit(a)
    return a,b,enc,tr.discount.to_numpy(float)[flex]

def fit(kind,rep,withz,cap,tr,q,blocks,seed,prepared=None):
    check(); ts=time.perf_counter()
    a,b,enc,y=prepared if prepared is not None else prepare(tr,q,blocks)
    cols=BASE.copy() if rep=='base' else list(a.columns)
    if withz: cols+=['relative'] if 'relative' not in cols else []
    else: cols=[c for c in cols if c!='relative']
    aa=enc.transform(a[cols],kind); bb=enc.transform(b[cols],kind)
    cats=[c for c in cols if c in enc.cats]
    if kind=='hgb':
        m=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=cap,
            max_leaf_nodes=15,min_samples_leaf=25,learning_rate=.08,l2_regularization=3,
            categorical_features=[c in cats for c in cols],early_stopping=False,random_state=seed)
        m.fit(aa,y); pred=m.predict(bb)
    elif kind=='lgb':
        m=LGBMRegressor(objective='regression_l1',n_estimators=cap,num_leaves=15,
            min_child_samples=25,learning_rate=.05,reg_lambda=5,verbosity=-1,n_jobs=4,random_state=seed)
        m.fit(aa,y,categorical_feature=cats); pred=m.predict(bb)
    else:
        m=CatBoostRegressor(loss_function='MAE',iterations=cap,depth=5,learning_rate=.05,
            l2_leaf_reg=5,thread_count=4,random_seed=seed,verbose=False,allow_writing_files=False)
        m.fit(aa,y,cat_features=cats); pred=m.predict(bb)
    pred=np.clip(pred,0,100); pred[q.price_firm.eq(1).to_numpy()]=0.
    assert np.isfinite(pred).all()
    return pred,time.perf_counter()-ts

def main():
    if (OUT/'run_info.json').exists() or list(OUT.glob('fold_*.npz')):
        raise FileExistsError('Archives P38 existantes')
    path=ROOT/'data/train.csv'
    assert sha(path)=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=clean(pd.read_csv(path,usecols=lambda c:c!='n_messages'))
    assert len(d)==5000 and d.id.is_unique and 'n_messages' not in d
    splits=list(KFold(5,shuffle=True,random_state=220319).split(d))
    blocks=np.zeros(len(d),int)
    for f,(_,iv) in enumerate(splits,1): blocks[iv]=f
    with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id) and np.array_equal(z['fold'],blocks)
    records=[]
    for f,(it,iv) in enumerate(splits,1):
        check(); ts=time.perf_counter()
        tr=d.iloc[it].copy(); q=d.iloc[iv].copy(); q['discount']=np.nan
        iblocks=blocks[it]
        trials=[]
        for j,(ia,ib) in enumerate(KFold(2,shuffle=True,random_state=380038+f).split(tr)):
            check()
            if f==1 and j==0 and '--resume-pilot' in __import__('sys').argv:
                pilot=json.loads((OUT/'pilot.json').read_text(encoding='utf-8'))
                if not pilot['go']: raise RuntimeError('Pilote défavorable')
                trials.append(pilot['trials'])
                continue
            ti=tr.iloc[ia].copy(); hi=tr.iloc[ib].copy()
            truth=hi.discount.to_numpy(float); hi['discount']=np.nan
            prep=prepare(ti,hi,iblocks[ia]); row={}
            for kind in KINDS:
                for cap in CAP[kind]:
                    pred,sec=fit(kind,'full',True,cap,ti,hi,iblocks[ia],380000+f,prep)
                    mask=hi.price_firm.eq(0).to_numpy()
                    row[f'{kind}:{cap}']=dict(loss=float(abs(truth[mask]-pred[mask]).sum()),
                                             n=int(mask.sum()),seconds=sec)
            trials.append(row)
            if f==1 and j==0:
                elapsed=time.perf_counter()-START
                projection=elapsed*20*1.5*1.2+20
                save('pilot.json',dict(seconds=elapsed,projected_total=projection,trials=row,go=projection<550))
                print('PILOTE',round(elapsed,1),'projection',round(projection,1),flush=True)
                if projection>=550: raise TimeoutError('Projection hors budget')
        selected={}
        for kind in KINDS:
            selected[kind]=min(CAP[kind],key=lambda cap:(
                sum(t[f'{kind}:{cap}']['loss'] for t in trials)/sum(t[f'{kind}:{cap}']['n'] for t in trials),cap))
        prep=prepare(tr,q,iblocks); preds={}; timing={}
        for kind in KINDS:
            for rep in REPS:
                for zflag in (False,True):
                    key=f'{kind}_{rep}_{int(zflag)}'
                    preds[key],timing[key]=fit(kind,rep,zflag,selected[kind],tr,q,iblocks,380000+f,prep)
        np.savez_compressed(OUT/f'fold_{f}.npz',idx=iv,**preds)
        rec=dict(fold=f,seconds=time.perf_counter()-ts,selected=selected,inner=trials,fit_seconds=timing)
        save(f'fold_{f}_info.json',rec); records.append(rec)
        print('PLI',f,round(rec['seconds'],1),selected,flush=True)
    save('run_info.json',dict(seed=220319,seconds=time.perf_counter()-START,
        train_sha256=sha(path),sha256={p:sha(OUT/p) for p in ('run.py','PROTOCOLE.md')},
        reserved_seeds_used=[],seconds_per_fold=[r['seconds'] for r in records]))

if __name__=='__main__': main()
