"""P37 — SVR directs, sélection imbriquée, sans mélange."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import hashlib, json, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.exceptions import ConvergenceWarning

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
START=time.perf_counter()
DEADLINE=START+850
COLS=['id','discount','price_firm','price_mad','reg_year','km','engine_l','n_photos',
      'seller_type','city','service_history','make','model']
CGRID=(.3,1.,3.)
GGRID=(.5,1.)
GRID={k:[(c,g) for c in CGRID for g in (GGRID if k=='C' else (None,))] for k in 'ABC'}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def check():
    if time.perf_counter()>=DEADLINE: raise TimeoutError('Budget P37 atteint')

def clean(d):
    d=d.copy()
    d.price_mad=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
    d.engine_l=d.engine_l.where(d.engine_l<=10,d.engine_l/1000)
    assert (d.price_mad>0).all() and (d.engine_l>0).all()
    for c in ('seller_type','city','service_history','make','model'):
        d[c]=d[c].astype('string').str.strip().str.replace(r'\s+',' ',regex=True).fillna('__NA__').astype(str)
    return d

def relative(ref,q):
    yr=ref.reg_year.clip(lower=2002)
    lp=np.log(ref.price_mad)
    med=lp.groupby(yr).median()
    offset=lp-yr.map(med)
    table=pd.DataFrame(dict(make=ref.make,model=ref.model,u=offset)).groupby(['make','model']).u.agg(['size','median'])
    keys=pd.MultiIndex.from_frame(q[['make','model']])
    m=table.reindex(keys)
    u=np.log(q.price_mad).to_numpy()-q.reg_year.clip(lower=2002).map(med).fillna(float(lp.median())).to_numpy()
    return u-np.where(m['size'].fillna(0).to_numpy()>=5,m['median'].fillna(0).to_numpy(),0.)

def cross_relative(ref,blocks):
    z=np.full(len(ref),np.nan)
    for block in np.unique(blocks):
        held=blocks==block
        z[held]=relative(ref.iloc[np.flatnonzero(~held)],ref.iloc[np.flatnonzero(held)])
    assert np.isfinite(z).all()
    return z

def numeric(d,z=None):
    a=pd.DataFrame(dict(year=d.reg_year,logprice=np.log(d.price_mad),km=d.km,
                         engine=d.engine_l,photos=d.n_photos)).reset_index(drop=True)
    if z is not None: a['relative']=z
    return a

class Prep:
    cats=['seller_type','city','service_history']
    def fit(self,d,z):
        self.num=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler())
        self.cat=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
        self.num.fit(numeric(d,z))
        self.cat.fit(d[self.cats])
        return self
    def transform(self,d,z):
        return np.column_stack([self.num.transform(numeric(d,z)),d.km.isna().to_numpy(float),
                                self.cat.transform(d[self.cats])])

def prepare(tr,q,blocks):
    z=cross_relative(tr,blocks); zq=relative(tr,q)
    flex=tr.price_firm.eq(0).to_numpy()
    t=tr.iloc[np.flatnonzero(flex)]
    out={}
    for name in ('A','B'):
        zz=z if name=='B' else None
        qq=zq if name=='B' else None
        prep=Prep().fit(t,zz[flex] if zz is not None else None)
        out[name]=(prep.transform(t,zz[flex] if zz is not None else None),prep.transform(q,qq))
    out['C']=out['B']
    return out,tr.discount.to_numpy(float)[flex]

def fit_one(a,b,y,kind,c,g):
    check(); ts=time.perf_counter()
    # scale est calculé sur la matrice du train, comme sklearn pour gamma='scale'.
    gamma=(g/(a.shape[1]*a.var()) if g is not None and a.var()>0 else (g if g is not None else 'scale'))
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always',ConvergenceWarning)
        model=SVR(kernel='rbf' if kind=='C' else 'linear',C=c,epsilon=0.,gamma=gamma,
                  tol=.001,shrinking=True,cache_size=256,max_iter=100000).fit(a,y)
    ok=model.fit_status_==0 and not any(issubclass(w.category,ConvergenceWarning) for w in ws)
    p=np.clip(model.predict(b),0,100)
    assert np.isfinite(p).all()
    return p,dict(ok=bool(ok),iterations=int(model.n_iter_),seconds=time.perf_counter()-ts,
                  gamma=float(gamma) if isinstance(gamma,(float,np.floating)) else gamma)

def inner(tr,q,blocks):
    truth=q.discount.to_numpy(float)[q.price_firm.eq(0)]
    q=q.copy(); q['discount']=np.nan
    arrays,y=prepare(tr,q,blocks)
    rows={}
    for kind in 'ABC':
        a,b=arrays[kind]
        for c,g in GRID[kind]:
            p,info=fit_one(a,b,y,kind,c,g)
            key=f'{kind}:{c}:{g}'
            rows[key]=dict(**info,loss_sum=float(abs(truth-p[q.price_firm.eq(0)]).sum()),n=len(truth))
    return rows

def main():
    if (OUT/'run_info.json').exists() or list(OUT.glob('fold_*.npz')):
        raise FileExistsError('Sorties P37 existantes, utiliser une copie neuve')
    path=ROOT/'data/train.csv'
    assert sha(path)=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
    d=clean(pd.read_csv(path,usecols=COLS))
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
        inner_splits=list(KFold(3,shuffle=True,random_state=370037+f).split(tr))
        trials=[]
        for j,(ia,ib) in enumerate(inner_splits):
            check(); tic=time.perf_counter()
            rows=inner(tr.iloc[ia],tr.iloc[ib],iblocks[ia])
            trials.append(rows)
            if f==1 and j==0:
                elapsed=time.perf_counter()-START
                projected=elapsed*15*1.2*(4000/2666)**2+30
                save('pilot.json',dict(seconds=elapsed,projected_total=projected,trials=rows,
                    go=bool(projected<850)))
                print('PILOTE',round(elapsed,1),'projection',round(projected,1),flush=True)
                if projected>=850: raise TimeoutError('Projection hors budget')
        selected={}; summaries={}
        for kind in 'ABC':
            candidates=[]
            for c,g in GRID[kind]:
                key=f'{kind}:{c}:{g}'
                rs=[t[key] for t in trials]
                loss=sum(r['loss_sum'] for r in rs)/sum(r['n'] for r in rs)
                if all(r['ok'] for r in rs): candidates.append((loss,c,g))
                summaries[key]=dict(mae=loss,all_converged=all(r['ok'] for r in rs),folds=rs)
            if not candidates: raise RuntimeError('Aucune configuration convergée pour '+kind)
            _,c,g=min(candidates,key=lambda v:(v[0],v[1],v[2] or 0))
            selected[kind]=(c,g)
        arrays,y=prepare(tr,q,iblocks)
        pred={}; fits={}
        for kind,(c,g) in selected.items():
            a,b=arrays[kind]
            p,info=fit_one(a,b,y,kind,c,g)
            if not info['ok']: raise RuntimeError('Non-convergence externe '+kind)
            p[q.price_firm.eq(1).to_numpy()]=0.
            pred[kind]=p; fits[kind]=info
        np.savez_compressed(OUT/f'fold_{f}.npz',idx=iv,**pred)
        record=dict(fold=f,seconds=time.perf_counter()-ts,selected=selected,inner=summaries,outer=fits)
        save(f'fold_{f}_info.json',record); records.append(record)
        print('PLI',f,round(record['seconds'],1),selected,flush=True)
    save('run_info.json',dict(seconds=time.perf_counter()-START,seed=220319,
        sha256={p:sha(OUT/p) for p in ('run.py','PROTOCOLE_EXECUTION.md')},
        train_sha256=sha(path),reserved_seeds_used=[],
        seconds_per_fold=[r['seconds'] for r in records]))

if __name__=='__main__': main()
