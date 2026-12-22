"""Analyse des sorties P57 sauvegardées, sans nouvel apprentissage."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, GroupKFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
EPS=1e-6


def auc(y,p):
    return float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None


def reliability(y,p):
    bins=[]
    for lo,hi in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.00000001]):
        m=(p>=lo)&(p<hi)
        if m.any(): bins.append(dict(lo=lo,hi=min(hi,1),n=int(m.sum()),pred=float(p[m].mean()),obs=float(y[m].mean())))
    ece=sum(v['n']*abs(v['pred']-v['obs']) for v in bins)/max(1,len(y))
    return dict(ece=ece,bins=bins)


def conditional(y,p):
    m=y!=1
    return (y[m]==2).astype(int),p[m,2]/np.maximum(p[m,0]+p[m,2],1e-15),m


def bootstrap(y,p,sellers):
    if len(np.unique(y))<2: return None
    codes,labels=pd.factorize(sellers); ng=len(labels)
    order=np.argsort(p,kind='stable'); yy=y[order]; cc=codes[order]; pp=p[order]
    starts=np.r_[0,np.flatnonzero(np.diff(pp)!=0)+1]
    rng=np.random.default_rng(570057); draws=[]
    for _ in range(1000):
        weights=np.bincount(rng.integers(0,ng,size=ng),minlength=ng)[cc]
        pos=np.add.reduceat(weights*yy,starts); neg=np.add.reduceat(weights*(1-yy),starts)
        den=pos.sum()*neg.sum()
        if den: draws.append(float(np.sum(pos*(np.cumsum(neg)-.5*neg))/den))
    return np.quantile(draws,[.025,.975]).tolist() if draws else None


def metrics(y,p,sellers,fold):
    if not len(y): return None
    cy,cp,m=conditional(y,p)
    fa={str(j):auc(*conditional(y[fold==j],p[fold==j])[:2]) for j in np.unique(fold)}
    ci=bootstrap(cy,cp,np.asarray(sellers)[m])
    one={}
    for k,name in enumerate(['negative','zero','positive']):
        yy=(y==k).astype(int)
        one[name]=dict(auc=auc(yy,p[:,k]),brier=float(((yy-p[:,k])**2).mean()),
                       calibration=reliability(yy,p[:,k]))
    stable=len(fa)==5 and sum(v is not None and v>.53 for v in fa.values())>=4 and ci is not None and ci[0]>.5
    return dict(n=len(y),class_counts=np.bincount(y,minlength=3).tolist(),conditional_n=len(cy),
        conditional_auc=auc(cy,cp),conditional_ci95=ci,fold_auc=fa,stable_signal=bool(stable),
        conditional_calibration=reliability(cy,cp) if len(cy) else None,
        multiclass_brier=float(((p-np.eye(3)[y])**2).sum(1).mean()),one_vs_rest=one)


def main():
    start=time.perf_counter(); d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
    y=d.discount.to_numpy(float); target=(d.price_firm.eq(0)&d.reg_year.le(2011)&d.km.isna()).to_numpy()
    result={'confirmation_seeds_used':[],'protocols':{}}
    for protocol in ('random','group'):
        splits=list(KFold(5,shuffle=True,random_state=220319).split(d) if protocol=='random' else
                    GroupKFold(5).split(d,groups=d.seller_id))
        idx=[]; signs=[]; base=[]; folds=[]; probs={'logistic':[],'gbm':[]}; imp=[]; sizes=[]
        for j,(_,iv) in enumerate(splits,1):
            path=OUT/f'{protocol}_{j}.npz'
            if not path.exists(): continue
            with np.load(path,allow_pickle=False) as z:
                assert np.array_equal(z['idx'],iv)
                idx.extend(iv); signs.extend(z['sign']); base.extend(z['base']); folds.extend([j]*len(iv))
                for k in probs: probs[k].extend(z[k])
            meta=json.loads((OUT/f'{protocol}_{j}.json').read_text()); imp.append(meta['importance'])
            sizes.append([j,meta['fit_n'],meta['cal_n'],meta['test_n']])
        if not idx:
            result['protocols'][protocol]={'completed_folds':[]}; continue
        ix=np.array(idx); sy=np.array(signs); b=np.array(base); f=np.array(folds)
        rec={'completed_folds':list(map(int,np.unique(f))),'sizes':sizes,'models':{},'importance':{}}
        residual=y[ix]-b
        rec['target_masses']={'y_zero':float((y[ix]==0).mean()),'y_0.3':float(np.isclose(y[ix],.3,atol=1e-10).mean()),
            'baseline_zero':float((abs(b)<EPS).mean()),'baseline_0.3':float((abs(b-.3)<EPS).mean()),
            'sign_by_target':{name:np.bincount(sy[m],minlength=3).tolist() for name,m in
                [('y_zero',y[ix]==0),('y_0.3',np.isclose(y[ix],.3,atol=1e-10)),('other',~((y[ix]==0)|np.isclose(y[ix],.3,atol=1e-10)))]}}
        masks={'all':np.ones(len(ix),bool),'target':target[ix], 'negotiable':d.price_firm.to_numpy()[ix]==0}
        for name,p in probs.items():
            p=np.array(p); rec['models'][name]={}
            for label,m in masks.items():
                rec['models'][name][label]=metrics(sy[m],p[m],d.seller_id.to_numpy()[ix][m],f[m])
            rec['importance'][name]={g:[v[name].get(g) for v in imp] for g in imp[0][name]}
        result['protocols'][protocol]=rec
    result['analysis_seconds']=time.perf_counter()-start
    (OUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print('Analyse',round(result['analysis_seconds'],1),'s',flush=True)


if __name__=='__main__': main()
