"""Analyze P24 OOF predictions and predeclared paired ablations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
NAMES=('s8','l1_onehot','smooth05_onehot','smooth2_onehot','l1_te','smooth05_te','smooth2_te','blend')

def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def main():
    d=pd.read_csv(ROOT/'data/train.csv'); y=d.discount.to_numpy(float); n=len(d)
    pred={k:np.full(n,np.nan) for k in NAMES}; repeat=np.full(n,np.nan)
    fold=np.zeros(n,int); rare=np.zeros(n,bool); unseen_version=np.zeros(n,bool)
    for f,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        with np.load(OUT/f'fold_{f}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv); fold[iv]=f
            for k in pred: pred[k][iv]=z[k]
            repeat[iv]=z['repeat']
        keys=['make','model']; counts=d.iloc[it].groupby(keys).size()
        rare[iv]=counts.reindex(pd.MultiIndex.from_frame(d.iloc[iv][keys]),fill_value=0).to_numpy()<=5
        versions=set(d.iloc[it].version.dropna().astype(str))
        unseen_version[iv]=~d.iloc[iv].version.fillna('__NA__').astype(str).isin(versions|{'__NA__'}).to_numpy()
    assert all(np.isfinite(v).all() for v in [*pred.values(),repeat])
    assert np.allclose(pred['blend'],(pred['s8']+pred['smooth2_te'])/2,rtol=0,atol=1e-12)
    losses={k:abs(y-p) for k,p in pred.items()}
    pairs=[('s8',k) for k in NAMES[1:]]
    pairs += [(a,b) for a,b in [('l1_onehot','l1_te'),('smooth05_onehot','smooth05_te'),('smooth2_onehot','smooth2_te'),
                                ('l1_onehot','smooth05_onehot'),('l1_onehot','smooth2_onehot'),
                                ('l1_te','smooth05_te'),('l1_te','smooth2_te')]]
    gains=np.column_stack([losses[a]-losses[b] for a,b in pairs]); mu=gains.mean(0)
    codes,sellers=pd.factorize(d.seller_id.astype(str)); ns=len(sellers)
    sums=np.column_stack([np.bincount(codes,weights=gains[:,j],minlength=ns) for j in range(len(pairs))])
    counts=np.bincount(codes,minlength=ns); rng=np.random.default_rng(240320); boot=np.empty((5000,len(pairs)))
    for i in range(0,5000,100):
        ix=rng.integers(0,ns,size=(100,ns)); boot[i:i+100]=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
    se=boot.std(0,ddof=1); critical=float(np.quantile(np.max(abs((boot-mu)/np.where(se>0,se,1)),axis=1),.95))
    contrasts=[]
    for j,(a,b) in enumerate(pairs):
        fg=[float(gains[fold==f,j].mean()) for f in range(1,6)]; low=float(mu[j]-critical*se[j]); high=float(mu[j]+critical*se[j])
        contrasts.append({'reference':a,'candidate':b,'gain':float(mu[j]),'ci95_simultaneous':[low,high],
                          'fold_gains':fg,'selected':bool(a=='s8' and mu[j]>=.03 and sum(x>0 for x in fg)>=4 and low>0)})
    scores={k:{'mae':float(losses[k].mean()),'fold_mae':[float(losses[k][fold==f].mean()) for f in range(1,6)],
               'residual_corr_s8':corr(y-pred[k],y-pred['s8']),
               'residual_corr_p22blend':corr(y-pred[k],y-pred['p22blend']) if 'p22blend' in pred else None} for k in NAMES}
    # P22 is a diagnostic reference only. It never enters training or weight selection.
    p22=np.empty(n)
    for f,(_,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        with np.load(ROOT/f'research/campagne_p22/fold_{f}.npz') as z:
            assert np.array_equal(z['idx'],iv); p22[iv]=z['blend']
    for k in NAMES:
        scores[k]['residual_corr_p22blend']=corr(y-pred[k],y-p22)
        scores[k]['opposite_sign_s8']=float(np.mean((y-pred[k])*(y-pred['s8'])<0))
        scores[k]['opposite_sign_p22blend']=float(np.mean((y-pred[k])*(y-p22)<0))
    neg=d.price_firm.eq(0).to_numpy(); old=d.reg_year.le(2011).to_numpy(); km=d.km.isna().to_numpy()
    dealer=d.seller_type.eq('dealer').to_numpy()
    masks={'all':np.ones(n,bool),'rare_model':rare,'common_model':~rare,'unseen_version':unseen_version,
        'dealer':dealer,'private':~dealer,'neg_dealer':neg&dealer,'neg_private':neg&~dealer,'firm':~neg,
        'old':old,'km_missing':km,'neg_old_missing':neg&old&km}
    rows=[]
    for seg,m in masks.items():
        if not m.any():continue
        for k in NAMES: rows.append({'segment':seg,'n':int(m.sum()),'model':k,'mae':float(losses[k][m].mean()),
                                      'gain_vs_s8':float((losses['s8'][m]-losses[k][m]).mean())})
    pd.DataFrame(rows).to_csv(OUT/'segments.csv',index=False)
    stability={'priority_seed_repeat_mean_abs':float(abs(pred['smooth2_te']-repeat).mean()),
               'priority_seed_repeat_p90_abs':float(np.quantile(abs(pred['smooth2_te']-repeat),.9)),
               'priority_seed_repeat_mae':float(abs(y-repeat).mean()),
               'priority_seed_repeat_corr':corr(pred['smooth2_te'],repeat)}
    report={'outer_seed':220319,'scores':scores,'contrasts':contrasts,'stability':stability,
        'bootstrap':{'draws':5000,'seed':240320,'clusters':ns,'critical':critical,'method':'max-|t| over 14 prespecified contrasts'}}
    (OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'scores':scores,'contrasts':contrasts[:7],'stability':stability},indent=2))

if __name__=='__main__':main()
