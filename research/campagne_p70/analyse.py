"""Evaluate saved pilot only. No model fitting or confirmation partitions."""
from models import limit_cpu
CPU=limit_cpu()
from models import CUTS, beta_parts, class_bounds
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import betainc, stdtr
from scipy.stats import kstest

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]; RUN=OUT/'run1'

def main():
    d=pd.read_csv(ROOT/'data/train.csv',usecols=['id','discount','price_mad','price_firm','reg_year','km','seller_type','city','lat','lon'])
    with np.load(RUN/'fold_1.npz',allow_pickle=False) as z: a={k:z[k].copy() for k in z.files}
    q=d.iloc[a['idx']].reset_index(drop=True); y=q.discount.to_numpy(float); flex=a['flex']; yy=y[flex]
    pred={k:a[k] for k in ['s11','B0','B1','B2']}; loss={k:abs(y-v) for k,v in pred.items()}
    info=json.loads((RUN/'fold_1_fit.json').read_text(encoding='utf8')); w=np.array(info['weights'])
    lo=a['price_lo']; hi=a['price_hi']; U=beta_parts(lo,hi)/(hi-lo)[:,None]; wrow=U@w
    prob=a['ordinal']; p1=a['control_ordinal']; cum=np.clip(np.cumsum(prob,axis=1)[:,:-1],0,1)
    b=np.arange(1,5); cond=(wrow[:,None,:]*betainc(b,5-b,cum[:,:,None])).sum(axis=2)
    p2=np.diff(np.column_stack([np.zeros(len(yy)),cond,np.ones(len(yy))]),axis=1)
    assert p2.min()>-1e-10 and abs(p2.sum(1)-1).max()<1e-10
    assert np.all(np.diff(cond,axis=1)>=-1e-10)
    truth=yy[:,None]<=CUTS
    cal={}
    for k,p in [('B0',prob),('B1',p1),('B2',p2)]:
        cp=np.cumsum(p,axis=1)[:,:-1]
        def reliability(col,event):
            m=(col>=.4)&(col<=.6)
            return dict(n=int(m.sum()),pred=float(col[m].mean()) if m.any() else None,
                observed=float(event[m].mean()) if m.any() else None)
        cal[k]=dict(ranked_brier=float(np.mean((cp-truth)**2)),
            brier_zero=float(np.mean((p[:,0]-(yy==0))**2)),
            brier_exact_03=float(np.mean((p[:,1]-(yy==.3))**2)),
            zero_near_half=reliability(p[:,0],yy==0),minimal_near_half=reliability(p[:,1],yy==.3),
            median_coverage_strict=float((yy<pred[k][flex]).mean()),
            median_coverage_inclusive=float((yy<=pred[k][flex]).mean()))
    rng=np.random.default_rng(700002); pit=lo+rng.random(len(lo))*(hi-lo)
    p=q.price_mad.to_numpy(float)[flex]; p=np.where(p<1000,p*1000,p)
    pricecal=dict(pit_ks=float(kstest(pit,'uniform').statistic),pit_mean=float(pit.mean()),
        pit_below={str(t):float((pit<t).mean()) for t in [.1,.5,.9]},
        median_log_price_mae=float(abs(np.log(p)-a['price_mu']).mean()),
        pit_histogram=np.histogram(pit,bins=np.linspace(0,1,11))[0].tolist())
    masks={'all':np.ones(len(q),bool),'flex':flex,'firm':~flex,'old':q.reg_year.le(2011).to_numpy(),
        'km_missing':q.km.isna().to_numpy(),'private':q.seller_type.eq('private').to_numpy(),
        'old_flex_missing':flex&q.reg_year.le(2011).to_numpy()&q.km.isna().to_numpy()}
    segments={k:dict(n=int(m.sum()),mae={name:float(l[m].mean()) for name,l in loss.items()})
              for k,m in masks.items() if m.any()}
    intervals={}
    for size in [.02,.05,.1]:
        keys=q.city.astype(str)+'|'+np.floor(q.lat/size).astype(str)+'|'+np.floor(q.lon/size).astype(str)
        codes,labels=pd.factorize(keys); n=len(labels); counts=np.bincount(codes,minlength=n)
        gains=np.column_stack([loss[k]-loss['B2'] for k in ['s11','B0','B1']])
        sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=n) for j in range(3)])
        draws=[]
        for _ in range(100):
            ix=rng.integers(0,n,size=(50,n)); draws.append(sums[ix].sum(1)/counts[ix].sum(1)[:,None])
        ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
        intervals[str(size)]=dict(blocks=n,ci95={k:ci[:,j].tolist() for j,k in enumerate(['s11','B0','B1'])})
    cities={}
    for city,ix in q.groupby('city').indices.items():
        keep=np.ones(len(q),bool); keep[ix]=False
        cities[str(city)]=dict(n=len(ix),gain_b2_vs_s11=float((loss['s11'][ix]-loss['B2'][ix]).mean()),
            gain_without_city=float((loss['s11'][keep]-loss['B2'][keep]).mean()))
    result=dict(scope='development fold 1 only',segments=segments,price_calibration=pricecal,
        discount_calibration=cal,spatial_block_ci95=intervals,city_sensitivity=cities,
        probability_checks=dict(max_copula_sum_error=float(abs(p2.sum(1)-1).max()),
            min_copula_class_probability=float(p2.min()),min_cdf_increment=float(np.diff(cond,axis=1).min()),
            median_rank_check=info['median_violation']))
    (RUN/'analysis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({k:result[k] for k in ['segments','price_calibration','discount_calibration','probability_checks']},indent=2))

if __name__=='__main__': main()
