"""Analyse des seuls plis corrigés de P58, sans entraînement."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]


def main():
    start=time.perf_counter(); d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
    y=d.discount.to_numpy(float); target=(d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()).to_numpy()
    result={'confirmation_seeds_used':[],'protocols':{}}; export={'id':d.id.to_numpy(dtype=str)}
    for protocol in ('random','group'):
        f=np.zeros(len(d),int); pred={k:np.full(len(d),np.nan) for k in ('base','direction','median')}; scales=[]
        for j in range(1,6):
            path=OUT/'validated'/f'{protocol}_{j}.npz'
            if not path.exists(): continue
            with np.load(path,allow_pickle=False) as z:
                ix=z['idx']; assert not f[ix].any(); f[ix]=j
                for k in pred: pred[k][ix]=z[k]
            meta=json.loads(path.with_suffix('.json').read_text(encoding='utf8')); scales.append(dict(fold=j,**meta))
        valid=f>0; rec={'completed_folds':list(map(int,np.unique(f[valid]))),'scales':scales,'segments':{}}
        result['protocols'][protocol]=rec
        if not valid.any(): continue
        b=pred['base']; loss={k:abs(y-v) for k,v in pred.items()}
        groups={'all':valid,'target':valid&target,'negotiable':valid&d.price_firm.eq(0).to_numpy(),
                'base_zero':valid&(abs(b)<=1e-6),'base_quasi':valid&(b>1e-6)&(b<=.3),
                'base_above_03':valid&(b>.3),'dealer':valid&d.seller_type.eq('dealer').to_numpy(),
                'private':valid&d.seller_type.eq('private').to_numpy()}
        codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels); rng=np.random.default_rng(580058)
        for label,m in groups.items():
            if not m.any(): continue
            counts=np.bincount(codes[m],minlength=ng)
            sums={k:np.bincount(codes[m],weights=(loss['base']-loss[k])[m],minlength=ng) for k in ('direction','median')}
            draws={k:[] for k in sums}
            for _ in range(100):
                ix=rng.integers(0,ng,size=(50,ng)); den=counts[ix].sum(1); ok=den>0
                for k in sums: draws[k].extend(sums[k][ix].sum(1)[ok]/den[ok])
            s={'n':int(m.sum()),'mae':{k:float(v[m].mean()) for k,v in loss.items()},'comparisons':{}}
            for k in sums:
                gain=loss['base']-loss[k]
                s['comparisons'][k]={'gain':float(gain[m].mean()),'fold_gain':{str(j):float(gain[m&(f==j)].mean())
                    for j in range(1,6) if (m&(f==j)).any()},'ci95':np.quantile(draws[k],[.025,.975]).tolist(),
                    'ci_bonferroni_3':np.quantile(draws[k],[.05/6,1-.05/6]).tolist()}
            rec['segments'][label]=s
        export[protocol+'_fold']=f
        for k,v in pred.items(): export[protocol+'_'+k]=v
    result['analysis_seconds']=time.perf_counter()-start
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    np.savez_compressed(OUT/'oof_aligned.npz',**export)
    print('Analyse',round(result['analysis_seconds'],1),'s')


if __name__=='__main__': main()
