"""Paired analysis of frozen P29 predictions. No fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MODELS = ('s8','p22','s9','censored','censored_split','truncated','mix_c','mix_cs','mix_t')
CONTRASTS = (('mix_c','s9'),('mix_c','mix_t'),('mix_c','mix_cs'),
             ('mix_cs','mix_t'),('mix_t','s9'))
LEVELS = np.array([.05,.10,.20,.35,.50,.65,.80,.90,.95])

def main():
    blocks=[]; info=[]
    for f in range(1,6):
        with np.load(OUT/f'fold_{f}.npz',allow_pickle=False) as z:
            b={k:z[k].copy() for k in z.files}
        b['fold']=np.full(len(b['idx']),f); blocks.append(b)
        info.append(json.loads((OUT/f'fold_{f}.json').read_text(encoding='utf-8')))
    z={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    assert np.array_equal(np.sort(z['idx']),np.arange(5000))
    d=pd.read_csv(ROOT/'data/train.csv',usecols=['discount','seller_type','price_firm','reg_year','km','n_photos'])
    d=d.iloc[z['idx']].reset_index(drop=True); y=d.discount.to_numpy(float)
    losses={m:abs(y-z[m]) for m in MODELS}
    overall={m:dict(mae=float(losses[m].mean()),gain_s9=float((losses['s9']-losses[m]).mean()),
                    fold_mae=[float(losses[m][z['fold']==f].mean()) for f in range(1,6)]) for m in MODELS}
    rng=np.random.default_rng(290320); draws=rng.integers(0,5,size=(10000,5))
    counts=np.array([(z['fold']==f).sum() for f in range(1,6)])
    comparisons=[]
    for a,b in CONTRASTS:
        delta=losses[b]-losses[a]
        sums=np.array([delta[z['fold']==f].sum() for f in range(1,6)])
        boot=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
        alpha=.05/len(CONTRASTS)
        comparisons.append(dict(candidate=a,reference=b,gain=float(delta.mean()),
            fold_gains=(sums/counts).tolist(),favorable_folds=int((sums>0).sum()),
            leave_one_fold_out=[float((sums.sum()-sums[i])/(counts.sum()-counts[i])) for i in range(5)],
            simultaneous_ci=np.quantile(boot,[alpha/2,1-alpha/2]).tolist()))
    masks={'all':np.ones(len(y),bool),'firm':d.price_firm.eq(1).to_numpy(),
        'flex':d.price_firm.eq(0).to_numpy(),'old':d.reg_year.le(2011).to_numpy(),
        'km_missing':d.km.isna().to_numpy(),'km_known':d.km.notna().to_numpy()}
    masks['old_flex_missing']=masks['old']&masks['flex']&masks['km_missing']
    for v in d.seller_type.unique():
        masks['seller_'+str(v)]=d.seller_type.eq(v).to_numpy()
        masks['seller_'+str(v)+'_flex']=masks['seller_'+str(v)]&masks['flex']
    photos=pd.cut(d.n_photos,[-np.inf,2,5,10,np.inf])
    for v in photos.dropna().unique(): masks['photos_'+str(v)]=photos.eq(v).to_numpy()
    rows=[]
    for group,mask in masks.items():
        if not mask.any(): continue
        for m in MODELS:
            rows.append(dict(segment=group,model=m,n=int(mask.sum()),mae=float(losses[m][mask].mean()),
                gain_s9=float((losses['s9'][mask]-losses[m][mask]).mean()),
                signed_error=float((y[mask]-z[m][mask]).mean())))
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    positive=y>0; tail=y>.3; calibration={}
    for name,p,obs,mask in [('p0',z['p0'],y==0,np.ones(len(y),bool)),
         ('minimal_censored',z['cm'],y==.3,positive),('minimal_p22',z['pm'],y==.3,positive)]:
        near=mask&(p>=.4)&(p<=.6)
        calibration[name]=dict(n=int(mask.sum()),predicted=float(p[mask].mean()),
            observed=float(obs[mask].mean()),brier=float(((p[mask]-obs[mask])**2).mean()),
            near_half_n=int(near.sum()),near_half_predicted=float(p[near].mean()) if near.any() else None,
            near_half_observed=float(obs[near].mean()) if near.any() else None)
    calibration['tail_quantile_coverage']={name:((y[tail,None]<=z[key][tail]).mean(axis=0)).tolist()
        for name,key in [('censored','cq'),('truncated','tq')]}
    result=dict(rows=len(y),seed=220319,overall=overall,contrasts=comparisons,
        calibration=calibration,levels=LEVELS.tolist(),
        tail_nll={k:float(np.mean([i[k] for i in info])) for k in ('tail_nll_c','tail_nll_t')},
        timing=dict(pilot=json.loads((OUT/'pilot.json').read_text(encoding='utf-8'))['seconds'],
                    folds=[i['seconds'] for i in info]),
        uncertainty='Bootstrap apparié de cinq blocs de plis, Bonferroni 5 contrastes. Fragile, apprentissages chevauchants.')
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('overall','contrasts','tail_nll','timing')},indent=2))

if __name__=='__main__': main()
