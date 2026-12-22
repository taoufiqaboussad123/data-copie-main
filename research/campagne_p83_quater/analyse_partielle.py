"""Analyse des seuls plis terminés après arrêt du budget."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import json,time,hashlib
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SEEDS=(84471613,84471614)
def main():
    start=time.perf_counter()
    d=pd.read_csv(ROOT/'data/train.csv',usecols=['id','discount','seller_id','seller_type',
                                                'price_firm','reg_year','km','city'])
    y=d.discount.to_numpy(float); records=[]; summaries={}
    for seed in SEEDS:
        rows=[]
        for f in range(1,6):
            p=OUT/f'fold_{seed}_{f}.npz'
            if not p.exists(): continue
            with np.load(p,allow_pickle=False) as z:
                ix=z['idx']; assert np.array_equal(z['id'],d.id.iloc[ix].to_numpy(dtype=str))
                assert not np.intersect1d(ix,z['train_idx']).size
                assert np.max(abs(z['T4']-.5*z['S11']-.5*z['T3']))<1e-10
                a=d.iloc[ix].copy()
                a['fold']=f; a['seed']=seed; a['neighbors']=z['neighbors']
                for k in ('S11','T3','T4'): a[k]=abs(y[ix]-z[k])
                rows.append(a)
        if rows:
            frame=pd.concat(rows,ignore_index=True); records.append(frame)
            summaries[str(seed)]=dict(completed_folds=sorted(frame.fold.unique().tolist()),
                n=len(frame),mae={k:float(frame[k].mean()) for k in ('S11','T3','T4')},
                fold_mae={str(f):{k:float(v[k].mean()) for k in ('S11','T3','T4')}
                          for f,v in frame.groupby('fold')},
                fold_gain={str(f):float((v.S11-v.T4).mean()) for f,v in frame.groupby('fold')},
                coverage=int((frame.neighbors>0).sum()))
    a=pd.concat(records,ignore_index=True)
    contrasts=[('S11','T3'),('S11','T4'),('T3','T4')]
    groups=[(str(s),a[a.seed.eq(s)]) for s in SEEDS]+[('partial_pooled',a)]
    codes,labels=pd.factorize(a.seller_id.astype(str)); ng=len(labels)
    sums=[]; counts=[]; names=[]; gains=[]
    for name,frame in groups:
        mask=np.ones(len(a),bool) if name=='partial_pooled' else a.seed.eq(int(name)).to_numpy()
        for r,t in contrasts:
            diff=(a[r]-a[t]).to_numpy()
            sums.append(np.bincount(codes,weights=diff*mask,minlength=ng))
            counts.append(np.bincount(codes,weights=mask,minlength=ng))
            names.append(f'{name}_{r}_{t}'); gains.append(float(diff[mask].mean()))
    sums=np.stack(sums); counts=np.stack(counts)
    rng=np.random.default_rng(834400); draws=[]
    for _ in range(100):
        ix=rng.integers(0,ng,size=(50,ng))
        draws.append((sums[:,ix].sum(axis=2)/counts[:,ix].sum(axis=2)).T)
    draws=np.concatenate(draws); alpha=.05/(2*len(names))
    comparisons={k:dict(gain=g,ci95_bonferroni=np.quantile(draws[:,j],[alpha,1-alpha]).tolist())
                 for j,(k,g) in enumerate(zip(names,gains))}
    segments={}
    for name,frame in groups:
        masks=dict(negociables=frame.price_firm.eq(0),fermes=frame.price_firm.eq(1),
            anciens_negociables_sans_km=frame.price_firm.eq(0)&frame.reg_year.le(2011)&frame.km.isna(),
            km_absent=frame.km.isna(),dealer=frame.seller_type.eq('dealer'),
            private=frame.seller_type.eq('private'))
        segments[name]={k:dict(n=int(m.sum()),mae={v:float(frame.loc[m,v].mean()) for v in ('S11','T3','T4')})
                        for k,m in masks.items() if m.any()}
    result=dict(status='incomplete_timeout',completed_folds=len(a)//1000,planned_folds=10,
        criteria_evaluable=False,seeds=summaries,comparisons=comparisons,segments=segments,
        partial_geography={str(city):dict(n=len(v),gain_T4=float((v.S11-v.T4).mean()))
                           for city,v in a.groupby('city')},seconds=time.perf_counter()-start)
    (OUT/'results_partiels.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(dict(seeds=summaries,comparisons=comparisons,seconds=result['seconds']),indent=2))
if __name__=='__main__': main()
