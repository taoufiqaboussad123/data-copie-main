"""Paired OOF analysis for the frozen P25 selection procedure."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
def main():
    d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float); n=len(d)
    names=('s8','optimized','blend')
    p={k:np.full(n,np.nan) for k in names}; p22=np.full(n,np.nan)
    fold=np.zeros(n,int); rare=np.zeros(n,bool)
    for f,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        with np.load(OUT/f'fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); fold[iv]=f
            for k in names: p[k][iv]=z[k]
        with np.load(ROOT/f'research/campagne_p22/fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv) and np.array_equal(z['s8'],p['s8'][iv])
            p22[iv]=z['blend']
        counts=d.iloc[it].groupby(['make','model']).size()
        rare[iv]=counts.reindex(pd.MultiIndex.from_frame(d.iloc[iv][['make','model']]),fill_value=0).to_numpy()<=5
    assert all(np.isfinite(v).all() for v in p.values()) and np.allclose(p['blend'],(p['s8']+p['optimized'])/2,atol=1e-12,rtol=0)
    loss={k:abs(y-v) for k,v in p.items()}
    pairs=[('s8','optimized'),('s8','blend'),('optimized','blend')]
    g=np.column_stack([loss[a]-loss[b] for a,b in pairs]); mu=g.mean(0)
    codes,ids=pd.factorize(d.seller_id.astype(str)); ns=len(ids)
    sums=np.column_stack([np.bincount(codes,weights=g[:,j],minlength=ns) for j in range(3)])
    counts=np.bincount(codes,minlength=ns); rng=np.random.default_rng(250320); boot=np.empty((5000,3))
    for i in range(0,5000,100):
        ix=rng.integers(0,ns,size=(100,ns))
        boot[i:i+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    se=boot.std(0,ddof=1)
    # Bonferroni normal approximation, two-sided 95% family coverage for 3 contrasts.
    from scipy.stats import norm
    critical=float(norm.ppf(1-.05/(2*len(pairs))))
    contrasts=[]
    for j,(a,b) in enumerate(pairs):
        fg=[float(g[fold==f,j].mean()) for f in range(1,6)]
        lo=float(mu[j]-critical*se[j]); hi=float(mu[j]+critical*se[j])
        contrasts.append(dict(reference=a,candidate=b,gain=float(mu[j]),fold_gains=fg,
            ci95_corrected=[lo,hi],selected=bool(a=='s8' and mu[j]>=.03 and sum(v>0 for v in fg)>=4 and lo>0)))
    scores={k:dict(mae=float(loss[k].mean()),fold_mae=[float(loss[k][fold==f].mean()) for f in range(1,6)],
        residual_corr_s8=corr(y-p[k],y-p['s8']),residual_corr_p22blend=corr(y-p[k],y-p22),
        mean_abs_change_s8=float(abs(p[k]-p['s8']).mean()),
        p90_abs_change_s8=float(np.quantile(abs(p[k]-p['s8']),.9)),
        opposite_sign_s8=float(np.mean((y-p[k])*(y-p['s8'])<0))) for k in names}
    neg=d.price_firm.eq(0).to_numpy(); dealer=d.seller_type.eq('dealer').to_numpy()
    old=d.reg_year.le(2011).to_numpy(); km=d.km.isna().to_numpy()
    masks={'all':np.ones(n,bool),'rare_model':rare,'common_model':~rare,'dealer':dealer,'private':~dealer,
      'firm':~neg,'negotiable':neg,'neg_dealer':neg&dealer,'neg_private':neg&~dealer,
      'old':old,'km_missing':km,'neg_old_missing':neg&old&km}
    rows=[dict(segment=s,n=int(m.sum()),model=k,mae=float(loss[k][m].mean()),
               gain_vs_s8=float((loss['s8'][m]-loss[k][m]).mean()))
          for s,m in masks.items() if m.any() for k in names]
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    np.savez_compressed(OUT/'oof_aligned.npz',idx=np.arange(n),fold=fold,**p)
    report=dict(scores=scores,contrasts=contrasts,bootstrap=dict(draws=5000,seed=250320,
        clusters=ns,method='paired seller cluster bootstrap, Bonferroni normal intervals',critical=critical))
    (OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
