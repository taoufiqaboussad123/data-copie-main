"""P86 : diagnostic descriptif des concessions, sans ajustement prédictif."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import rankdata
from sklearn.model_selection import KFold

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SHA='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
def main():
    start=time.perf_counter(); path=ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    d=pd.read_csv(path,usecols=['id','discount','price_firm','km','reg_year','price_mad','seller_type','seller_id','city'])
    assert len(d)==5000 and d.id.is_unique
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
        fold=z['fold'].copy(); s11=z['adaptive'].copy()
    with np.load(ROOT/'research/campagne_p36/oof_aligned.npz',allow_pickle=False) as z:
        assert np.array_equal(z['id'],d.id.to_numpy(dtype=str)) and np.array_equal(z['fold'],fold)
        A=z['A'].copy()
    s12=np.full(len(d),np.nan)
    for j,(it,iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        with np.load(ROOT/f'research/campagne_p83_ter/fold_{j}.npz',allow_pickle=False) as z:
            assert np.array_equal(z['idx'],iv) and np.array_equal(z['train_idx'],it)
            assert np.array_equal(z['id'],d.id.iloc[iv].to_numpy(dtype=str))
            assert np.array_equal(iv,np.flatnonzero(fold==j))
            assert np.max(abs(z['T0']-s11[iv]))<1e-9
            s12[iv]=z['T4']
    assert np.isfinite(s12).all() and np.isfinite(A).all()
    y=d.discount.to_numpy(float); flex=d.price_firm.eq(0).to_numpy()
    old=flex & d.reg_year.le(2011).to_numpy() & d.km.isna().to_numpy()
    assert old.sum()==492
    price=d.price_mad.to_numpy(float); price=np.where(price<1000,price*1000,price)
    assert np.all(price>0)
    sellers=d.seller_id.fillna('__missing__').astype(str).to_numpy()
    features={'age':2026-d.reg_year.to_numpy(float),'log_price':np.log(price),'A':A,
              'dealer':d.seller_type.eq('dealer').to_numpy(float),
              'casablanca':d.city.eq('Casablanca').to_numpy(float)}
    def desc(m):
        v=y[m]; tail=v[v>.3]; n=len(v)
        if not n: return dict(n=0)
        return dict(n=n,zero=int((v==0).sum()),atom03=int((v==.3).sum()),
            tail=len(tail),tail_q=np.quantile(tail,[.1,.25,.5,.75,.9]).tolist() if len(tail) else [],
            tail_ge10=int((tail>=10).sum()),tail_ge15=int((tail>=15).sum()),
            mae_s11=float(np.mean(abs(v-s11[m]))),mae_s12=float(np.mean(abs(v-s12[m]))),
            median_res_s12=float(np.median(v-s12[m])))
    masks={'old':old,'flex':flex}
    summaries={}
    for name,m in masks.items():
        summaries[name]={'all':desc(m),'folds':[desc(m&(fold==f)) for f in range(1,6)],
            's12_bins':{str(b):desc(m&(np.digitize(s12,[.3,3,8,15])==b)) for b in range(5)}}
    # Pics de fréquences, uniquement descriptifs. Variations de largeur et origine.
    modes={}
    for name,m in masks.items():
        modes[name]=[]
        for width in (1.,2.,3.):
            for offset in (0.,width/2):
                edges=np.arange(offset-width, max(float(y.max()),30)+2*width,width)
                def peaks(mask):
                    v=y[mask&(y>.3)]; h,_=np.histogram(v,bins=edges)
                    pk,props=find_peaks(h,prominence=max(3,round(len(v)*.025)))
                    order=sorted(zip(pk,props['prominences']),key=lambda t:-t[1])[:5]
                    return [{'center':float((edges[i]+edges[i+1])/2),'count':int(h[i]),'prominence':float(pr)} for i,pr in order]
                modes[name].append(dict(width=width,offset=offset,all=peaks(m),
                    folds=[peaks(m&(fold==f)) for f in range(1,6)]))
    # Comparaisons prédéfinies dans les remises >0,3, à prédiction S12 comparable.
    # Corrélation de rang centrée dans les cellules pli × tranche S12.
    bins=np.digitize(s12,[.3,3,8,15]); cell=fold*10+bins
    def assoc(x,cut):
        mask=old&(y>.3)&np.isfinite(x); target=(y>=cut).astype(float)
        xx=[]; yy=[]; ii=[]
        for c in np.unique(cell[mask]):
            ix=np.flatnonzero(mask&(cell==c))
            if len(ix)<8 or np.ptp(x[ix])==0 or np.ptp(target[ix])==0: continue
            a=rankdata(x[ix])/len(ix); b=target[ix]
            xx.extend(a-a.mean()); yy.extend(b-b.mean()); ii.extend(ix)
        if len(ii)<30: return dict(n=len(ii),rho=None,ci_corrected=None,fold_rho=[])
        a=np.array(xx); b=np.array(yy); ix=np.array(ii)
        codes,labels=pd.factorize(sellers[ix]); ng=len(labels)
        sums=np.zeros((ng,3)); np.add.at(sums,codes,np.column_stack([a*b,a*a,b*b]))
        rng=np.random.default_rng(860086); draws=[]
        for _ in range(40):
            v=sums[rng.integers(0,ng,size=(100,ng))].sum(axis=1)
            draws.extend(v[:,0]/np.sqrt(v[:,1]*v[:,2]))
        rho=float(np.corrcoef(a,b)[0,1]); fr=[]
        for f in range(1,6):
            s=fold[ix]==f
            fr.append(float(np.corrcoef(a[s],b[s])[0,1]) if s.sum()>2 and np.std(a[s])>0 and np.std(b[s])>0 else None)
        alpha=.05/(2*len(features)*2)
        return dict(n=len(ix),sellers=ng,rho=rho,ci_corrected=np.quantile(draws,[alpha,1-alpha]).tolist(),fold_rho=fr)
    associations={name:{str(cut):assoc(x,cut) for cut in (10,15)} for name,x in features.items()}
    robust=[]
    for name,values in associations.items():
        for cut,r in values.items():
            if r['rho'] is None: continue
            lo,hi=r['ci_corrected']; signs=sum(v is not None and v*r['rho']>0 for v in r['fold_rho'])
            if (lo>0 or hi<0) and signs>=4: robust.append(name+' >= '+cut)
    out=dict(train_sha256=SHA,seed=220319,summary=summaries,histogram_peaks=modes,
             associations_old_positive=associations,robust_descriptive_contrasts=robust,
             elapsed_seconds=time.perf_counter()-start,
             caveats=['Pics de classes, sensibles au découpage et à la taille des groupes, sans test de multimodalité.',
                      'Corrélations exploratoires conditionnées par pli et tranche de S12, sur Y>0,3 uniquement.',
                      'IC bootstrap vendeur, 4000 tirages, Bonferroni pour 10 contrastes ; prédictions et cellules figées.',
                      'Seuils 10 et 15 sont des indicateurs descriptifs, pas des étiquettes de régimes latents.'])
    (OUT/'results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(json.dumps(dict(summary=summaries['old'],associations=associations,robust=robust,seconds=out['elapsed_seconds']),ensure_ascii=False))
if __name__=='__main__': main()
