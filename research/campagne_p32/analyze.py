"""Analyze frozen P32 OOF predictions. No fitting."""
from pathlib import Path
import hashlib, json, time, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
if '--explicit' in sys.argv: OUT=OUT/'explicit'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    start=time.perf_counter(); d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float); n=len(d)
    pred={}; fold=np.zeros(n,int); rare=np.zeros(n,bool)
    for f,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        fold[iv]=f
        counts=d.iloc[it].groupby(['make','model']).size()
        rare[iv]=[counts.get((a,b),0)<10 for a,b in zip(d.iloc[iv].make,d.iloc[iv].model)]
        with np.load(OUT/f'fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv)
            for k in z.files:
                if k=='idx': continue
                if k not in pred: pred[k]=np.full(n,np.nan)
                pred[k][iv]=z[k]
        path=OUT/f'depth8_fold_{f}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                assert np.array_equal(z['idx'],iv)
                if 'depth8' not in pred: pred['depth8']=np.full(n,np.nan)
                pred['depth8'][iv]=z['pred']
    assert all(np.isfinite(p).all() for p in pred.values())
    with np.load(ROOT/'research/campagne_p30/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['fold'],fold) and np.array_equal(z['idx'],np.arange(n))
        assert np.array_equal(z['s9'],pred['s9'])
    loss={k:abs(y-p) for k,p in pred.items()}; names=[k for k in pred if k!='s9']
    gain=np.column_stack([loss['s9']-loss[k] for k in names])
    codes,sellers=pd.factorize(d.seller_id.astype(str)); ns=len(sellers)
    sums=np.column_stack([np.bincount(codes,weights=gain[:,j],minlength=ns) for j in range(len(names))])
    counts=np.bincount(codes,minlength=ns); rng=np.random.default_rng(320320); boot=np.empty((5000,len(names)))
    for i in range(0,5000,50):
        ix=rng.integers(0,ns,size=(50,ns)); boot[i:i+50]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    crit=float(norm.ppf(1-.05/(2*len(names)))); se=boot.std(0,ddof=1)
    scores={}; contrasts={}
    for k,p in pred.items():
        r=y-p; r9=y-pred['s9']
        scores[k]=dict(mae=float(loss[k].mean()),fold_mae=[float(loss[k][fold==f].mean()) for f in range(1,6)],
            residual_corr_s9=float(np.corrcoef(r,r9)[0,1]),opposite_sign_s9=float(np.mean(r*r9<0)),
            mean_abs_prediction_change=float(abs(p-pred['s9']).mean()))
    for j,k in enumerate(names):
        mu=float(gain[:,j].mean()); fg=[float(gain[fold==f,j].mean()) for f in range(1,6)]
        ci=[mu-crit*float(se[j]),mu+crit*float(se[j])]; fav=sum(v>1e-10 for v in fg)
        contrasts[k]=dict(gain=mu,fold_gains=fg,favorable_folds=fav,corrected_ci=ci,
                           selected=bool(mu>=.03 and fav>=4 and ci[0]>0))
    masks={'all':np.ones(n,bool),'rare_model':rare,'common_model':~rare,
        'old':d.reg_year.le(2011),'km_missing':d.km.isna(),'dealer':d.seller_type.eq('dealer'),
        'private':d.seller_type.eq('private'),'firm':d.price_firm.eq(1),'flex':d.price_firm.eq(0),
        'old_flex_missing':d.reg_year.le(2011)&d.price_firm.eq(0)&d.km.isna()}
    rows=[]
    for group,mask in masks.items():
        mask=np.asarray(mask,bool)
        for k in pred:
            rows.append(dict(segment=group,n=int(mask.sum()),model=k,mae=float(loss[k][mask].mean()),
                gain_s9=float((loss['s9'][mask]-loss[k][mask]).mean())))
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    corrs={a:{b:float(np.corrcoef(y-pred[a],y-pred[b])[0,1]) for b in pred} for a in pred}
    result=dict(seed=220319,rows=n,scores=scores,contrasts=contrasts,residual_correlations=corrs,
        bootstrap=dict(draws=5000,seed=320320,clusters=ns,contrasts=len(names),critical=crit,
                       method='paired seller-cluster bootstrap SE, normal Bonferroni'),
        seconds=time.perf_counter()-start)
    np.savez_compressed(OUT/'oof_aligned.npz',idx=np.arange(n),id=d.id.to_numpy(dtype=str),fold=fold,rare=rare,**pred)
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(scores={k:v['mae'] for k,v in scores.items()},contrasts=contrasts),indent=2))
if __name__=='__main__': main()
