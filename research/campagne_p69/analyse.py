"""Pilot analysis only. No fitting, no reserved partitions."""
from pathlib import Path
import json
from model import limit_cpu
CPU=limit_cpu()
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
RUN=OUT/'v2'; ROOT=OUT.parents[1]
KINDS=['A0','A1','Asep','A2']

def main():
    d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
    with np.load(RUN/'fold_1.npz',allow_pickle=False) as z:
        idx=z['idx'].copy(); pred={k:z[k].copy() for k in ['s11']+KINDS}
        probs={k:(z[k+'_p0'].copy(),z[k+'_pm'].copy()) for k in KINDS}; density=z['density'].copy()
    q=d.iloc[idx].reset_index(drop=True); y=q.discount.to_numpy(float); flex=q.price_firm.eq(0).to_numpy()
    assert len(q)==1000 and all(np.isfinite(p).all() for p in pred.values())
    loss={k:abs(y-p) for k,p in pred.items()}
    masks={'all':np.ones(len(q),bool),'negotiable':flex,'firm':~flex,'old':q.reg_year.le(2011).to_numpy(),
        'km_missing':q.km.isna().to_numpy(),'private':q.seller_type.eq('private').to_numpy(),
        'dealer':q.seller_type.eq('dealer').to_numpy(),
        'old_flex_km_missing':flex&q.reg_year.le(2011).to_numpy()&q.km.isna().to_numpy(),
        'private_flex':flex&q.seller_type.eq('private').to_numpy(),
        'density_0_4':flex&(density<5),'density_5_19':flex&(density>=5)&(density<20),
        'density_20_plus':flex&(density>=20)}
    segments={}
    for label,m in masks.items():
        if not m.any(): continue
        segments[label]=dict(n=int(m.sum()),mae={k:float(v[m].mean()) for k,v in loss.items()},
            a2_signed_median=float(np.median((y-pred['A2'])[m])))
    calibration={}
    for k,(p0,pm) in probs.items():
        pos=flex&(y>0); p03=(1-p0)*pm; m=flex&(p0>=.4)&(p0<=.6)
        calibration[k]=dict(brier_zero=float(np.mean((p0[flex]-(y[flex]==0))**2)),
            brier_minimal_given_positive=float(np.mean((pm[pos]-(y[pos]==.3))**2)),
            brier_minimal_marginal=float(np.mean((p03[flex]-(y[flex]==.3))**2)),
            p0_near_half=dict(n=int(m.sum()),pred=float(p0[m].mean()) if m.any() else None,
                              observed=float((y[m]==0).mean()) if m.any() else None),
            median_coverage_strict=float((y[flex]<pred[k][flex]).mean()),
            median_coverage_inclusive=float((y[flex]<=pred[k][flex]).mean()))
    # Conditional on saved predictions; spatial block resampling, not iid rows.
    rng=np.random.default_rng(690002); intervals={}
    for size in [.02,.05,.1]:
        keys=q.city.astype(str)+'|'+np.floor(q.lat/size).astype(str)+'|'+np.floor(q.lon/size).astype(str)
        codes,labels=pd.factorize(keys); n=len(labels); counts=np.bincount(codes,minlength=n)
        gains=np.column_stack([loss[k]-loss['A2'] for k in ['s11','A0','A1','Asep']])
        sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=n) for j in range(4)])
        draws=[]
        for _ in range(100):
            ix=rng.integers(0,n,size=(50,n)); draws.append(sums[ix].sum(1)/counts[ix].sum(1)[:,None])
        ci=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
        intervals[str(size)]=dict(blocks=n,ci95={k:ci[:,j].tolist() for j,k in enumerate(['s11','A0','A1','Asep'])})
    cities={}
    for city,ix in q.groupby('city').indices.items():
        keep=np.ones(len(q),bool); keep[ix]=False
        cities[str(city)]=dict(n=len(ix),gain_a2_vs_s11=float((loss['s11'][ix]-loss['A2'][ix]).mean()),
            gain_without_city=float((loss['s11'][keep]-loss['A2'][keep]).mean()),
            gain_a2_vs_a1_without_city=float((loss['A1'][keep]-loss['A2'][keep]).mean()))
    near={}
    for label,m in [('zero',flex&(y==0)),('minimal',flex&(y==.3)),('tail',flex&(y>.3))]:
        near[label]=dict(n=int(m.sum()),signed_mean=float((y-pred['A2'])[m].mean()),
            signed_median=float(np.median((y-pred['A2'])[m])),mae=float(loss['A2'][m].mean()))
    result=dict(scope='development fold 1 only, seed 220319',segments=segments,calibration=calibration,
        spatial_block_ci95=intervals,city_sensitivity=cities,signed_errors_by_observed_mass=near,
        notes=['Block intervals conditional on fitted predictions; no refitting or multiplicity correction.',
               'Density counts all training negotiables within 0.04 degrees in the same city.',
               'City removal changes evaluation rows only, not the fitted model.'])
    (RUN/'analysis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({'segments':{k:segments[k] for k in ['all','old','km_missing','private','old_flex_km_missing']},
                      'calibration':calibration,'block_ci':intervals},indent=2))

if __name__=='__main__': main()
