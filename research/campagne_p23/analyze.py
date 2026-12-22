"""Paired P23 analysis on aligned outer predictions, with valuation diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from research.campagne_01 import validation as val

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
NAMES=('s8','hier','uncertain','adjusted','blend')

def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def main():
    d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float); n=len(d)
    pred={k:np.full(n,np.nan) for k in NAMES}; diag=np.full((n,9),np.nan)
    fold=np.zeros(n,int); rare=np.zeros(n,bool)
    for f,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        with np.load(OUT/f'fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); fold[iv]=f
            for k in NAMES: pred[k][iv]=z[k]
            diag[iv]=z['diagnostics']
        keys=['make','model']; counts=d.iloc[it].groupby(keys).size()
        ix=pd.MultiIndex.from_frame(d.iloc[iv][keys]); rare[iv]=counts.reindex(ix,fill_value=0).to_numpy()<=5
    assert np.isfinite(diag).all() and all(np.isfinite(v).all() for v in pred.values())
    assert np.allclose(pred['blend'],(pred['s8']+pred['uncertain'])/2,rtol=0,atol=1e-12)
    loss={k:abs(y-v) for k,v in pred.items()}; cand=NAMES[1:]
    gain=np.column_stack([loss['s8']-loss[k] for k in cand]); mu=gain.mean(0)
    codes,sellers=pd.factorize(d.seller_id.astype(str)); ns=len(sellers)
    sums=np.column_stack([np.bincount(codes,weights=gain[:,j],minlength=ns) for j in range(len(cand))])
    counts=np.bincount(codes,minlength=ns); rng=np.random.default_rng(230320); boot=np.empty((5000,len(cand)))
    for i in range(0,5000,100):
        ix=rng.integers(0,ns,size=(100,ns)); boot[i:i+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    se=boot.std(0,ddof=1); critical=float(np.quantile(np.max(abs((boot-mu)/np.where(se>0,se,1)),axis=1),.95))
    scores={k:{'mae':float(loss[k].mean()),'fold_mae':[float(loss[k][fold==f].mean()) for f in range(1,6)]} for k in NAMES}
    for j,k in enumerate(cand):
        fg=[float(gain[fold==f,j].mean()) for f in range(1,6)]; low=mu[j]-critical*se[j]
        scores[k].update(gain=float(mu[j]),fold_gains=fg,simultaneous_ci95=[float(low),float(mu[j]+critical*se[j])],
            selected=bool(mu[j]>=.03 and sum(v>0 for v in fg)>=4 and low>0),
            residual_correlation=corr(y-pred['s8'],y-pred[k]),
            opposite_sign_fraction=float(np.mean((y-pred['s8'])*(y-pred[k])<0)))
    neg=d.price_firm.eq(0).to_numpy(); old=d.reg_year.le(2011).to_numpy(); km=d.km.isna().to_numpy()
    no=diag[:,4]==0; dealer=d.seller_type.eq('dealer').to_numpy()
    masks={'all':np.ones(n,bool),'rare_model':rare,'common_model':~rare,'old':old,'recent':~old,
        'km_missing':km,'km_known':~km,'no_comparables':no,'with_comparables':~no,
        'neg_old_missing':neg&old&km,'neg_no_comparables':neg&no,'dealer':dealer,'private':~dealer}
    rows=[]
    for seg,m in masks.items():
        if not m.any():continue
        for k in NAMES: rows.append({'segment':seg,'n':int(m.sum()),'model':k,'mae':float(loss[k][m].mean()),
                                    'gain_vs_s8':float((loss['s8'][m]-loss[k][m]).mean())})
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    logp=np.log(val.normalized(d,'deux').price_mad.to_numpy(float))
    actual=logp+np.log1p(-y/100); estimated=logp-diag[:,0]-diag[:,1]
    err=actual-estimated; sd=np.sqrt(diag[:,2]**2+diag[:,3]**2)
    bins=[]
    for ix in np.array_split(np.argsort(sd),5):
        bins.append({'n':len(ix),'predicted_sd':float(sd[ix].mean()),'rmse':float(np.sqrt(np.mean(err[ix]**2))),
                     'mae':float(abs(err[ix]).mean()),'coverage_90_normal':float(np.mean(abs(err[ix])<=1.645*sd[ix]))})
    unc={'log_net_rmse':float(np.sqrt(np.mean(err**2))),'log_net_mae':float(abs(err).mean()),
         'mean_residual_sd_proxy':float(diag[:,2].mean()),'mean_partition_sd':float(diag[:,3].mean()),
         'mean_reliability':float(diag[:,7].mean()),'no_comparables':int(no.sum()),'bins':bins,
         'spearman_sd_absolute_error':float(spearmanr(sd,abs(err)).statistic),
         'coverage_90_normal':float(np.mean(abs(err)<=1.645*sd))}
    report={'outer_seed':220319,'scores':scores,'uncertainty':unc,'bootstrap':{'draws':5000,'seed':230320,
        'clusters':ns,'critical':critical,'method':'simultaneous max-|t| vs S8'},
        'definitions':{'rare_model':'at most 5 make-model examples in outer training',
            'old':'year <= 2011','no_comparables':'no strict comparable in any valuation subfit',
            'coverage':'normal approximation, not a calibrated prediction interval'}}
    (OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'scores':scores,'uncertainty':unc},indent=2))

if __name__=='__main__':main()
