"""Analyze completed P22 outer folds, paired by official row index."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
NAMES=('s8','fixed','shared','blend')

def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def main():
    d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float); n=len(d)
    preds={k:np.full(n,np.nan) for k in NAMES}; probs={k:np.full(n,np.nan) for k in ('p0_fixed','pm_fixed','p0_shared','pm_shared')}
    folds=np.zeros(n,int); expected=list(KFold(5,shuffle=True,random_state=220319).split(d))
    for f,(_,ix) in enumerate(expected,1):
        with np.load(OUT/f'fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],ix) and not folds[ix].any(); folds[ix]=f
            for k in preds: preds[k][ix]=z[k]
            for k in probs: probs[k][ix]=z[k]
    assert (folds>0).all() and all(np.isfinite(x).all() for x in [*preds.values(),*probs.values()])
    assert np.allclose(preds['blend'],(preds['s8']+preds['shared'])/2,rtol=0,atol=1e-12)
    loss={k:abs(y-v) for k,v in preds.items()}; names=NAMES[1:]
    gains=np.column_stack([loss['s8']-loss[k] for k in names]); means=gains.mean(0)
    codes,sellers=pd.factorize(d.seller_id.astype(str)); ns=len(sellers)
    sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=ns) for j in range(3)])
    counts=np.bincount(codes,minlength=ns); rng=np.random.default_rng(220320); boot=np.empty((5000,3))
    for i in range(0,5000,100):
        ix=rng.integers(0,ns,size=(100,ns)); boot[i:i+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    se=boot.std(0,ddof=1); q=float(np.quantile(np.max(abs((boot-means)/np.where(se>0,se,1)),axis=1),.95))
    scores={k:{'mae':float(loss[k].mean()),'fold_mae':[float(loss[k][folds==f].mean()) for f in range(1,6)]} for k in NAMES}
    for j,k in enumerate(names):
        fg=[float(gains[folds==f,j].mean()) for f in range(1,6)]
        scores[k].update(gain=float(means[j]),fold_gains=fg,simultaneous_ci95=[float(means[j]-q*se[j]),float(means[j]+q*se[j])],
                         selected=bool(means[j]>=.03 and sum(v>0 for v in fg)>=4 and means[j]-q*se[j]>0),
                         residual_correlation=corr(y-preds['s8'],y-preds[k]),
                         opposite_sign_fraction=float(np.mean((y-preds['s8'])*(y-preds[k])<0)))
    neg=d.price_firm.eq(0).to_numpy(); dealer=d.seller_type.eq('dealer').to_numpy()
    km=d.km.isna().to_numpy(); old=d.reg_year.le(2011).to_numpy(); ph=d.n_photos.to_numpy()
    masks={'all':np.ones(n,bool),'dealer':dealer,'private':~dealer,'firm':~neg,'negotiable':neg,
           'neg_dealer':neg&dealer,'neg_private':neg&~dealer,'photos_0_2':ph<=2,'photos_3_5':(ph>=3)&(ph<=5),
           'photos_6_10':ph>=6,'old':old,'km_missing':km,'neg_old_missing':neg&old&km,'neg_missing':neg&km}
    rows=[]
    for seg,m in masks.items():
        if not m.any(): continue
        for k in NAMES:rows.append({'segment':seg,'n':int(m.sum()),'model':k,'mae':float(loss[k][m].mean()),
                                    'gain_vs_s8':float((loss['s8'][m]-loss[k][m]).mean())})
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    cal={}
    for name in ('fixed','shared'):
        cal[name]={}
        p0=probs[f'p0_{name}']; pm=probs[f'pm_{name}']
        for head,p,target,mask in [('p0',p0,y==0,np.ones(n,bool)),('p0_neg',p0,y==0,neg),
            ('pm_given_positive',pm,y<=.3,(y>0)&(neg if name=='fixed' else True)),
            ('cdf_03',p0+(1-p0)*pm,y<=.3,np.ones(n,bool)),('cdf_03_neg',p0+(1-p0)*pm,y<=.3,neg)]:
            bins=[]
            for lo,hi in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.0000001]):
                m=mask&(p>=lo)&(p<hi)
                if m.any():bins.append({'range':[lo,min(hi,1.)],'n':int(m.sum()),'pred':float(p[m].mean()),'observed':float(target[m].mean())})
            near=mask&(p>=.4)&(p<=.6)
            cal[name][head]={'brier':float(np.mean((p[mask]-target[mask])**2)), 'bins':bins,
                'near_half':{'n':int(near.sum()),'pred':float(p[near].mean()) if near.any() else None,
                             'observed':float(target[near].mean()) if near.any() else None}}
    report={'seed':220319,'scores':scores,'bootstrap':{'seller_clusters':ns,'draws':5000,'seed':220320,
            'method':'simultaneous max-|t| across three contrasts against S8','critical':q},'calibration':cal}
    (OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'scores':scores,'bootstrap':report['bootstrap']},indent=2))

if __name__=='__main__':main()
