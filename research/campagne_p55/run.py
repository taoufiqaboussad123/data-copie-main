"""P55 : corrections médianes imbriquées, sans imputation kilométrique."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

from pathlib import Path
import hashlib
import json
import time
import warnings
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'


def target(d):
    return d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()


def log_price(d):
    p=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
    assert (p>0).all()
    return np.log(p.to_numpy(float))


def price_reference(fit,queries):
    lp=log_price(fit); prior=float(lp.mean()); levels=[]
    for cols,alpha in [(['make'],30),(['make','model'],20),(['make','model','reg_year'],10)]:
        sums=defaultdict(lambda:[0.,0])
        for k,v in zip(map(tuple,fit[cols].astype(str).to_numpy()),lp):
            sums[k][0]+=v; sums[k][1]+=1
        levels.append((cols,alpha,sums))
    def apply(q):
        ref=np.full(len(q),prior)
        for cols,alpha,sums in levels:
            keys=map(tuple,q[cols].astype(str).to_numpy())
            ref=np.array([(sums[k][0]+alpha*r)/(sums[k][1]+alpha) if k in sums else r
                          for k,r in zip(keys,ref)])
        return log_price(q)-ref
    return [apply(q) for q in queries]


def design(d,gap,joint):
    old=d.reg_year.le(2011).to_numpy(float)
    engine=d.engine_l.where(d.engine_l<=10,d.engine_l/1000).fillna(0).to_numpy(float)
    x={'gap':gap,'age':2011-d.reg_year.to_numpy(float),'engine':engine,
       'power':d.fiscal_power.to_numpy(float),'photos':d.n_photos.to_numpy(float),
       'dealer':d.seller_type.eq('dealer').to_numpy(float),'km_missing':d.km.isna().to_numpy(float),
       'old':old,'gap_old':gap*old}
    if joint:
        flags={'version_missing':d.version.isna().to_numpy(float),'color_missing':d.color.isna().to_numpy(float),
               'service_missing':d.service_history.isna().to_numpy(float),
               'technical_missing':d[['fuel','body_type','seats','doors']].isna().any(axis=1).to_numpy(float)}
        x.update(flags); x['missing_count']=sum(flags.values())
        for k,v in flags.items(): x['gap_'+k]=gap*v
    return pd.DataFrame(x)


def main():
    start=time.perf_counter(); deadline=start+900
    path=ROOT/'data/train.csv'; assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=lambda c:c!='n_messages'); n=len(d); y=d.discount.to_numpy(float)
    with np.load(ROOT/'research/campagne_p54/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        fold=z['fold'].copy(); s11=z['s11'].copy(); p54=z['p54'].copy()
    t=target(d).to_numpy(); flex=d.price_firm.eq(0).to_numpy()
    pred={k:s11.copy() for k in ('p54_segment','economic','joint')}; fits=[]
    pred['p54_segment'][t]=p54[t]
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
        for j in range(1,6):
            if time.perf_counter()>deadline: raise TimeoutError('Budget P55')
            with np.load(ROOT/f'research/campagne_p53/fold_{j}.npz',allow_pickle=False) as z:
                fit,cal,iv,cp=z['fit'].copy(),z['cal'].copy(),z['idx'].copy(),z['cal_pred'].copy()
                assert np.allclose(z['s11'],s11[iv],atol=1e-12,rtol=0)
            assert np.array_equal(iv,np.flatnonzero(fold==j))
            assert not np.intersect1d(fit,cal).size and not np.intersect1d(np.r_[fit,cal],iv).size
            assert np.array_equal(np.sort(np.r_[fit,cal]),np.flatnonzero(fold!=j))
            use=flex[cal]; ci=cal[use]; qi=iv[t[iv]]
            gaps=price_reference(d.iloc[fit],[d.iloc[ci],d.iloc[qi]])
            rec={'fold':j,'calibration_n':len(ci),'target_calibration_n':int(t[ci].sum()),'target_validation_n':len(qi)}
            for label,joint in [('economic',False),('joint',True)]:
                a=design(d.iloc[ci],gaps[0],joint); b=design(d.iloc[qi],gaps[1],joint)
                scaler=StandardScaler().fit(a); aa=scaler.transform(a); bb=scaler.transform(b)
                weights=np.where(t[ci],3.,1.)
                model=QuantileRegressor(quantile=.5,alpha=.10,solver='highs',solver_options={'threads':1})
                model.fit(aa,(y[cal]-cp)[use],sample_weight=weights)
                pred[label][qi]=np.clip(s11[qi]+.5*model.predict(bb),0,100)
                rec[label]={'intercept':float(model.intercept_),
                            'coefficients':dict(zip(a.columns,map(float,model.coef_)))}
            fits.append(rec)
            print('pli',j,'calibration',len(ci),'segment',int(t[ci].sum()),flush=True)
    assert all(np.isfinite(v).all() and np.array_equal(v[~t],s11[~t]) for v in pred.values())
    losses={'s11':abs(y-s11),**{k:abs(y-v) for k,v in pred.items()}}
    groups={'all':np.ones(n,bool),'target':t,'target_dealer':t&d.seller_type.eq('dealer').to_numpy(),
            'target_private':t&d.seller_type.eq('private').to_numpy(),'other':~t}
    codes,labels=pd.factorize(d.seller_id.astype(str)); ng=len(labels); rng=np.random.default_rng(550055)
    results={}
    for label,m in groups.items():
        if not m.any(): continue
        rec={'n':int(m.sum()),'mae':{k:float(v[m].mean()) for k,v in losses.items()},'comparisons':{}}
        counts=np.bincount(codes[m],minlength=ng)
        for k in pred:
            gain=losses['s11'][m]-losses[k][m]; sums=np.bincount(codes[m],weights=gain,minlength=ng); draws=[]
            for _ in range(100):
                ix=rng.integers(0,ng,size=(50,ng)); den=counts[ix].sum(1)
                draws.extend(sums[ix].sum(1)[den>0]/den[den>0])
            rec['comparisons'][k]={'gain':float(gain.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist(),
                'ci_bonferroni_3':np.quantile(draws,[.05/6,1-.05/6]).tolist(),
                'fold_gain':[float((losses['s11']-losses[k])[m&(fold==j)].mean()) if (m&(fold==j)).any() else None for j in range(1,6)]}
        results[label]=rec
    fields=['version','color','service_history','fuel','body_type','seats','doors']
    missing=d.loc[t,fields].isna()
    availability={'fields':fields,'missing_counts':missing.sum().astype(int).to_dict(),
        'patterns':int(missing.drop_duplicates().shape[0]),
        'count_distribution':{str(k):int(v) for k,v in missing.sum(1).value_counts().sort_index().items()}}
    result={'seed':220319,'confirmation_seeds_used':[],'segments':results,'availability':availability,
            'fits':fits,'seconds':time.perf_counter()-start}
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    np.savez_compressed(OUT/'oof_aligned.npz',id=d.id.to_numpy(dtype=str),fold=fold,s11=s11,target=t,**pred)
    print('Terminé',round(result['seconds'],1),'s',flush=True)


if __name__=='__main__': main()
