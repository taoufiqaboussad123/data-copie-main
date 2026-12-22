"""Paired P34 analysis of frozen OOF outputs. No fitting."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import norm
from research.campagne_p34.technical import COH, TECH
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float); n=len(d)
    pred={}; states={}; fold=np.zeros(n,int); gaps={}
    for f in range(1,6):
        with np.load(OUT/f'fold_{f}.npz',allow_pickle=False) as z:
            ix=z['idx']; fold[ix]=f
            for k in z.files:
                if k=='idx': continue
                if k in TECH+COH:
                    if k not in states: states[k]=np.empty(n,dtype=object)
                    states[k][ix]=z[k]
                elif k.startswith('price_gap_'):
                    if k not in gaps: gaps[k]=np.full(n,np.nan)
                    gaps[k][ix]=z[k]
                else:
                    if k not in pred: pred[k]=np.full(n,np.nan)
                    pred[k][ix]=z[k]
    assert (fold>0).all() and all(np.isfinite(p).all() for p in pred.values())
    with np.load(ROOT/'research/campagne_p31/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str)) and np.array_equal(z['fold'],fold)
        assert np.array_equal(z['s9'],pred['s9'])
    for k in ('tech','coh','joint','aux'):
        assert np.allclose(pred[k],pred['s9']+.375*(pred['a_'+k]-pred['a_base']),atol=1e-12,rtol=0)
    loss={k:abs(y-p) for k,p in pred.items()}
    contrasts=[(k,'s9') for k in ('tech','coh','joint','aux','blend_joint')]
    contrasts += [('a_'+k,'a_base') for k in ('tech','coh','joint','aux')]
    contrasts += [('joint','tech'),('joint','coh'),('aux','joint')]
    gains=np.column_stack([loss[b]-loss[a] for a,b in contrasts])
    codes,ids=pd.factorize(d.seller_id.astype(str)); ns=len(ids); counts=np.bincount(codes,minlength=ns)
    sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=ns) for j in range(len(contrasts))])
    rng=np.random.default_rng(340320); boot=np.empty((5000,len(contrasts)))
    for i in range(0,5000,50):
        ix=rng.integers(0,ns,size=(50,ns)); boot[i:i+50]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    crit=float(norm.ppf(1-.05/(2*len(contrasts)))); se=boot.std(0,ddof=1)
    scores={k:dict(mae=float(v.mean()),fold_mae=[float(v[fold==f].mean()) for f in range(1,6)],
        residual_corr_s9=float(np.corrcoef(y-pred[k],y-pred['s9'])[0,1]),
        opposite_sign_s9=float(np.mean((y-pred[k])*(y-pred['s9'])<0))) for k,v in loss.items()}
    tests={}
    for j,(a,b) in enumerate(contrasts):
        g=gains[:,j]; mu=float(g.mean()); fg=[float(g[fold==f].mean()) for f in range(1,6)]
        ci=[mu-crit*float(se[j]),mu+crit*float(se[j])]; fav=sum(x>1e-10 for x in fg)
        tests[a+' vs '+b]=dict(gain=mu,fold_gains=fg,favorable_folds=fav,corrected_ci=ci,
            selected=bool(b=='s9' and mu>=.03 and fav>=4 and ci[0]>0))
    masks={'all':np.ones(n,bool),'firm':d.price_firm.eq(1),'flex':d.price_firm.eq(0),
        'old':d.reg_year.le(2011),'km_missing':d.km.isna(),'dealer':d.seller_type.eq('dealer'),
        'private':d.seller_type.eq('private'),'version_missing':d.version.isna(),
        'old_flex_missing':d.reg_year.le(2011)&d.price_firm.eq(0)&d.km.isna()}
    for c in COH:
        for state in ('coherent','divergent','absent','ambiguous'):
            masks[c+'_'+state]=states[c]==state
    matrix=np.stack([states[c] for c in COH])
    masks['any_divergent']=(matrix=='divergent').any(0)
    masks['all_absent']=(matrix=='absent').all(0)
    masks['ambiguous_no_divergence']=(matrix=='ambiguous').any(0)&~masks['any_divergent']
    masks['coherent_no_divergence']=(matrix=='coherent').any(0)&~masks['any_divergent']&~masks['ambiguous_no_divergence']
    rows=[]
    for group,mask in masks.items():
        mask=np.asarray(mask,bool)
        if not mask.any(): continue
        for k,l in loss.items():
            rows.append(dict(segment=group,n=int(mask.sum()),model=k,mae=float(l[mask].mean()),
                gain_s9=float((loss['s9'][mask]-l[mask]).mean())))
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    price=np.log1p(d.price_mad.where(d.price_mad>=1000,d.price_mad*1000).to_numpy(float))
    price_scores={k:float(abs(v).mean()) for k,v in gaps.items()}
    records=json.loads((OUT/'run_info.json').read_text())['records']
    chosen=np.where(np.array([r['price']['use_enriched'] for r in records])[fold-1],
                    gaps['price_gap_enriched'],gaps['price_gap_base'])
    price_scores['selected']=float(abs(chosen).mean())
    result=dict(rows=n,seed=220319,scores=scores,contrasts=tests,price_log_mae=price_scores,
        extraction={k:pd.Series(v).value_counts().to_dict() for k,v in states.items() if k in COH or k.startswith('extract_')},
        bootstrap=dict(draws=5000,seed=340320,clusters=ns,contrasts=len(contrasts),critical=crit,
            method='paired seller-cluster bootstrap SE, normal Bonferroni'),
        train_sha256=sha(ROOT/'data/train.csv'))
    np.savez_compressed(OUT/'oof_aligned.npz',idx=np.arange(n),id=d.id.to_numpy(dtype=str),fold=fold,
        **pred,**{k:np.asarray(v,dtype=str) for k,v in states.items()},**gaps)
    result['oof_sha256']=sha(OUT/'oof_aligned.npz')
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(scores={k:v['mae'] for k,v in scores.items()},contrasts=tests),indent=2))
if __name__=='__main__': main()
