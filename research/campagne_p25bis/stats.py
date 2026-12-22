"""Paired seller-cluster inference on aligned, already computed predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

def correlation(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def summarize(d,fold,pred,seed):
    y=d.discount.to_numpy(float); n=len(d)
    assert all(len(p)==n and np.isfinite(p).all() for p in pred.values())
    loss={k:abs(y-p) for k,p in pred.items()}; names=[k for k in pred if k!='s8']
    g=np.column_stack([loss['s8']-loss[k] for k in names]); mu=g.mean(0)
    codes,ids=pd.factorize(d.seller_id.astype(str)); ns=len(ids)
    sums=np.column_stack([np.bincount(codes,weights=g[:,j],minlength=ns) for j in range(len(names))])
    counts=np.bincount(codes,minlength=ns); rng=np.random.default_rng(seed); boot=np.empty((5000,len(names)))
    for i in range(0,5000,100):
        ix=rng.integers(0,ns,size=(100,ns))
        boot[i:i+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    se=boot.std(0,ddof=1); crit=float(norm.ppf(1-.05/(2*len(names))))
    scores={}; contrasts={}
    for k in pred:
        scores[k]=dict(mae=float(loss[k].mean()),fold_mae=[float(loss[k][fold==f].mean()) for f in range(1,6)],
          residual_corr_s8=correlation(y-pred[k],y-pred['s8']),
          opposite_sign_s8=float(np.mean((y-pred[k])*(y-pred['s8'])<0)),
          mean_abs_prediction_change=float(abs(pred[k]-pred['s8']).mean()))
    for j,k in enumerate(names):
        fg=[float(g[fold==f,j].mean()) for f in range(1,6)]
        lo=float(mu[j]-crit*se[j]); hi=float(mu[j]+crit*se[j])
        contrasts[k]=dict(gain=float(mu[j]),fold_gains=fg,ci95_corrected=[lo,hi],
          fraction_lower_absolute_error=float(np.mean(g[:,j]>0)),
          selected=bool(mu[j]>=.03 and sum(x>0 for x in fg)>=4 and lo>0))
    masks={'all':np.ones(n,bool),'dealer':d.seller_type.eq('dealer').to_numpy(),
      'private':d.seller_type.eq('private').to_numpy(),'firm':d.price_firm.eq(1).to_numpy(),
      'negotiable':d.price_firm.eq(0).to_numpy(),'old':d.reg_year.le(2011).to_numpy(),
      'km_missing':d.km.isna().to_numpy(),
      'neg_old_missing':(d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()).to_numpy()}
    rows=[dict(segment=s,n=int(m.sum()),model=k,mae=float(loss[k][m].mean()),
          gain_vs_s8=float((loss['s8'][m]-loss[k][m]).mean()))
          for s,m in masks.items() if m.any() for k in pred]
    corrs={a:{b:correlation(y-pred[a],y-pred[b]) for b in pred} for a in pred}
    return dict(scores=scores,contrasts=contrasts,residual_correlations=corrs,
        bootstrap=dict(draws=5000,seed=seed,clusters=ns,critical=crit,method='seller cluster bootstrap SE, Bonferroni normal')),pd.DataFrame(rows)
