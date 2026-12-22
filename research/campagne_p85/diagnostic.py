"""P85 : statistiques descriptives de prix, aucun entraînement prédictif."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def summary(x):
    x=np.asarray(x); x=x[np.isfinite(x)]
    return dict(n=len(x),mean=float(x.mean()),quantiles=np.quantile(x,[0,.1,.25,.5,.75,.9,1]).tolist()) if len(x) else dict(n=0)

def main():
    start=time.perf_counter()
    path=ROOT/'data/train.csv'; assert sha(path)==SHA
    cols=['id','make','model','reg_year','price_mad','price_firm','km','seller_id','seller_type','discount']
    d=pd.read_csv(path,usecols=cols); n=len(d); assert n==5000 and d.id.is_unique
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        fold=z['fold'].copy(); s11=z['adaptive'].copy()
    s12=np.full(n,np.nan); features=np.full((n,8),np.nan)
    seller=d.seller_id.fillna('__missing__').astype(str).to_numpy()
    typ=d.seller_type.fillna('__missing__').astype(str).to_numpy()
    p=d.price_mad.to_numpy(float); p=np.where(p<1000,p*1000,p)
    assert np.isfinite(p).all() and (p>0).all()
    p=np.log(p); year=d.reg_year.to_numpy(float)
    make=d.make.fillna('__missing__').astype(str).to_numpy()
    model=d.model.fillna('__missing__').astype(str).to_numpy()
    bands=np.floor(year/4)*4
    def keys(indices,level):
        if level==0: return [()] * len(indices)
        arrays=[make,model,bands][:level]
        return list(zip(*(a[indices] for a in arrays)))
    def market(it,iq):
        # Exclusion de tout le vendeur dans chaque niveau, y compris pour le repli global.
        ref=np.zeros(len(iq)); alphas=[30,20,10]
        for level,alpha in enumerate([None]+alphas):
            totals={}; byseller={}
            for k,s,v in zip(keys(it,level),seller[it],p[it]):
                a,b=totals.get(k,(0.,0)); totals[k]=(a+v,b+1)
                a,b=byseller.get((k,s),(0.,0)); byseller[k,s]=(a+v,b+1)
            for j,(k,s) in enumerate(zip(keys(iq,level),seller[iq])):
                a,b=totals.get(k,(0.,0)); c,e=byseller.get((k,s),(0.,0))
                ref[j]=(a-c)/(b-e) if level==0 and b>e else (0. if level==0 else (a-c+alpha*ref[j])/(b-e+alpha))
        assert np.all(ref>0)
        return p[iq]-ref
    for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(iv,np.flatnonzero(fold==j))
        with np.load(ROOT/f'research/campagne_p83_ter/fold_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv) and np.array_equal(z['train_idx'],it)
            assert np.array_equal(z['id'],d.id.iloc[iv].to_numpy(dtype=str))
            assert np.max(abs(z['T0']-s11[iv]))<1e-9
            s12[iv]=z['T4']
        # Les prix du pli externe ne participent pas aux références de son train.
        gt=market(it,it); gq=market(it,iv)
        hist=pd.DataFrame(dict(s=seller[it],t=typ[it],g=gt))
        global_sum=float(gt.sum()); global_n=len(gt)
        by={k:v.g.to_numpy() for k,v in hist.groupby('s',sort=False)}
        types={k:v for k,v in hist.groupby('t',sort=False)}
        for pos,(i,g) in enumerate(zip(iv,gq)):
            vals=by.get(seller[i],np.array([],float)); count=len(vals)
            same=types.get(typ[i]); other=same.loc[same.s!=seller[i],'g'].to_numpy() if same is not None else np.array([])
            prior=float(other.mean()) if len(other) else 0.
            mu=float(vals.mean()) if count else np.nan
            med=float(np.median(vals)) if count else np.nan
            sd=float(vals.std(ddof=1)) if count>1 else np.nan
            shr=(count*mu+10*prior)/(count+10) if count else prior
            features[i]=g,count,mu,med,sd,shr,g-shr,prior
    assert np.isfinite(s12).all() and np.isfinite(features[:,[0,1,5,6,7]]).all()
    y=d.discount.to_numpy(float); flex=d.price_firm.eq(0).to_numpy(); dealer=typ=='dealer'
    gap,count,mu,med,sd,shr,individual,prior=features.T
    masks={'all':np.ones(n,bool),'flex':flex,'dealer_flex':dealer&flex,
           'dealer_flex_n5':dealer&flex&(count>=5),'dealer_flex_n10':dealer&flex&(count>=10),
           'old_flex_no_km':flex&(year<=2011)&d.km.isna().to_numpy()}
    coverage={k:dict(n=int(m.sum()),known=int((m&(count>0)).sum()),n5=int((m&(count>=5)).sum()),
                     n10=int((m&(count>=10)).sum()),n25=int((m&(count>=25)).sum())) for k,m in masks.items()}
    desc={k:{name:summary(v[m]) for name,v in zip(('gap','seller_n','seller_mean','seller_median','seller_sd','seller_shrunk','individual'),features.T[:7])} for k,m in masks.items()}
    # Associations descriptives de rang dans cellules prédéfinies, centrées par pli.
    cell=np.array([f'{f}|{t}|{int(pf)}|{g}|{int(k)}' for f,t,pf,g,k in zip(fold,typ,~flex,np.digitize(gap,[-.15,0,.15]),d.km.isna())])
    def assoc(x,e,mask):
        xs=[]; ys=[]; ids=[]
        for c in np.unique(cell[mask]):
            ix=np.flatnonzero(mask&(cell==c)&np.isfinite(x))
            if len(ix)<20 or np.ptp(x[ix])<1e-12 or np.ptp(e[ix])<1e-12: continue
            a=rankdata(x[ix]); b=rankdata(e[ix]); a=(a-a.mean())/len(ix); b=(b-b.mean())/len(ix)
            xs.extend(a); ys.extend(b); ids.extend(ix)
        if len(ids)<30: return dict(n=len(ids),rho=None,ci95=None,fold_rho=[])
        a=np.array(xs); b=np.array(ys); ix=np.array(ids)
        rho=float(np.corrcoef(a,b)[0,1]); codes,labels=pd.factorize(seller[ix]); ng=len(labels)
        sums=np.zeros((ng,3)); np.add.at(sums,codes,np.column_stack([a*b,a*a,b*b]))
        rng=np.random.default_rng(850085); draws=[]
        for _ in range(30):
            v=sums[rng.integers(0,ng,size=(100,ng))].sum(axis=1)
            draws.extend(v[:,0]/np.sqrt(v[:,1]*v[:,2]))
        fr=[]
        for f in range(1,6):
            m=fold[ix]==f
            fr.append(float(np.corrcoef(a[m],b[m])[0,1]) if m.sum()>2 else None)
        return dict(n=len(ix),sellers=ng,rho=rho,ci95=np.quantile(draws,[.025,.975]).tolist(),fold_rho=fr)
    associations={}
    for name,x in [('seller_shrunk',shr),('individual',individual),('seller_sd',sd),('seller_mean',mu),('seller_median',med)]:
        associations[name]={}
        for modelname,pred in [('S11',s11),('S12',s12)]:
            associations[name][modelname]={}
            for group in ('dealer_flex_n5','old_flex_no_km','flex'):
                associations[name][modelname][group]=assoc(x,y-pred,masks[group]&(count>=5))
    out=dict(train_sha256=SHA,fold_seed=220319,coverage=coverage,descriptions=desc,
        associations=associations,mae={k:{'S11':float(abs(y[m]-s11[m]).mean()),'S12':float(abs(y[m]-s12[m]).mean())} for k,m in masks.items()},
        elapsed_seconds=time.perf_counter()-start,
        limitations=['Corrélations exploratoires, IC non corrigés pour comparaisons multiples.',
                     'Référence de prix descriptive différente de A de S11/S12 ; absence de preuve de gain prédictif.',
                     'Pli externe exclu des références ; vendeur exclu des références de marché.'])
    dump('results.json',out)
    np.savez_compressed(OUT/'features_oof.npz',idx=np.arange(n),id=d.id.to_numpy(dtype=str),fold=fold,
                        features=features,columns=np.array(['gap','seller_n','seller_mean','seller_median','seller_sd','seller_shrunk','individual','prior']))
    print(json.dumps({'coverage':coverage,'elapsed_seconds':out['elapsed_seconds'], 'primary':{k:{m:v['dealer_flex_n5'] for m,v in a.items()} for k,a in associations.items()}},ensure_ascii=False))

if __name__=='__main__': main()
