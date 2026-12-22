"""Diagnostic descriptif P51, sans ajustement de modèle."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SHA = 'a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a)>2 and a.std()>0 and b.std()>0 else None


def main():
    start = time.perf_counter()
    path = ROOT/'data/train.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    d = pd.read_csv(path, usecols=lambda c: c!='n_messages')
    with np.load(ROOT/'research/campagne_p45/oof_aligned.npz', allow_pickle=False) as z:
        assert np.array_equal(z['id'], d.id.to_numpy(dtype=str))
        fold, s9, s11 = z['fold'].copy(), z['s9'].copy(), z['adaptive'].copy()
    for j, (_, iv) in enumerate(KFold(5,shuffle=True,random_state=220319).split(d),1):
        assert np.array_equal(np.flatnonzero(fold==j),iv)
    y=d.discount.to_numpy(float); r9=y-s9; r11=y-s11
    gain=abs(r9)-abs(r11)
    flex=d.price_firm.eq(0).to_numpy()
    groups={'all':np.ones(len(d),bool),'negotiable':flex,
            'dealer':d.seller_type.eq('dealer').to_numpy(),'private':d.seller_type.eq('private').to_numpy(),
            'km_missing':d.km.isna().to_numpy(),'km_present':d.km.notna().to_numpy(),
            'old_flexible_km_missing':flex & d.reg_year.le(2011).to_numpy() & d.km.isna().to_numpy()}
    def describe(m):
        return dict(n=int(m.sum()),s9_mae=float(abs(r9[m]).mean()),s11_mae=float(abs(r11[m]).mean()),
                    geo_gain=float(gain[m].mean()),error_share=float(abs(r11[m]).sum()/abs(r11).sum()),
                    median_signed=float(np.median(r11[m])))
    result={'seed':220319,'n':len(d),'segments':{k:describe(m) for k,m in groups.items()}}

    # Décomposition algébrique de la correction S11 existante, sans nouveau modèle.
    exact=np.zeros(len(d)); other=np.zeros(len(d)); n_exact=np.zeros(len(d),int); n_all=np.zeros(len(d),int)
    for j in range(1,6):
        tr=d[(fold!=j)&flex]; q=d[fold==j]
        for city, pos in q.groupby('city').indices.items():
            ref=tr[tr.city.eq(city)]; qq=q.iloc[pos]; ix=qq.index.to_numpy()
            if ref.empty: continue
            dist=np.hypot(qq.lat.to_numpy()[:,None]-ref.lat.to_numpy(),qq.lon.to_numpy()[:,None]-ref.lon.to_numpy())
            allowed=(dist<.04)&(qq.seller_id.to_numpy()[:,None]!=ref.seller_id.to_numpy())
            order=np.argsort(dist,axis=1,kind='stable')
            ranked=np.take_along_axis(allowed,order,axis=1)
            ranked &= np.cumsum(ranked,axis=1)<=20
            mask=np.zeros_like(allowed); np.put_along_axis(mask,order,ranked,axis=1)
            n=mask.sum(1); e=mask & (dist==0); vals=ref.discount.to_numpy()-ref.discount.mean()
            exact[ix]=.5*(e@vals)/(n+5); other[ix]=.5*((mask & (dist>0))@vals)/(n+5)
            n_exact[ix]=e.sum(1); n_all[ix]=n
    raw=np.clip(s9+exact+other,0,100)
    raw[~flex]=s9[~flex]
    assert np.allclose(raw,s11,atol=1e-10,rtol=0)
    result['geo']={'parity_max':float(abs(raw-s11).max()),'with_neighbors':int((flex&(n_all>0)).sum()),
        'with_exact_other_seller':int((flex&(n_exact>0)).sum()),
        'mean_abs_exact_component':float(abs(exact[flex]).mean()),
        'mean_abs_nonexact_component':float(abs(other[flex]).mean()),
        'exact_neighbor_group':describe(flex&(n_exact>0)),
        'no_exact_neighbor_group':describe(flex&(n_exact==0))}

    # Paires du même pli uniquement, pour ne pas croiser les réponses des modèles OOF.
    pairs=[]
    for _,h in d[flex].groupby([fold[flex], 'city']):
        idx=h.index.to_numpy(); a,b=np.triu_indices(len(idx),1); a,b=idx[a],idx[b]
        keep=d.seller_id.to_numpy()[a]!=d.seller_id.to_numpy()[b]
        pairs.append(np.column_stack([a[keep],b[keep]]))
    ij=np.concatenate(pairs); a,b=ij.T
    dist=np.hypot(d.lat.to_numpy()[a]-d.lat.to_numpy()[b],d.lon.to_numpy()[a]-d.lon.to_numpy()[b])
    result['pairs']={}
    for label,m in [('same_coordinate',dist==0),('positive_under_01',(dist>0)&(dist<.01)),
                    ('01_03',(dist>=.01)&(dist<.03)),('03_06',(dist>=.03)&(dist<.06)),('over_06',dist>=.06)]:
        i,j=a[m],b[m]
        # Corrélation symétrisée, sans orientation arbitraire.
        def sym(v): return corr(np.r_[v[i],v[j]],np.r_[v[j],v[i]])
        result['pairs'][label]=dict(n=len(i),s9_residual_corr=sym(r9),s11_residual_corr=sym(r11),
                                   s9_sign_corr=sym(np.sign(r9)))

    # Descriptions des informations de précision / disponibilité, sans ajustement.
    price=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
    km=d.km
    flags={'price_raw_scaled':d.price_mad.lt(1000), 'price_round_5000':price.mod(5000).eq(0),
           'price_round_1000':price.mod(1000).eq(0),'km_round_1000':km.notna()&km.mod(1000).eq(0),
           'km_round_10000':km.notna()&km.mod(10000).eq(0),
           'service_missing':d.service_history.isna(),'version_missing':d.version.isna(),
           'body_missing':d.body_type.isna(),'color_missing':d.color.isna()}
    # Contraste descriptif de médianes par strates, avec pondération par petit groupe.
    # Pour km arrondi, exclure les km absents afin de comparer des valeurs renseignées.
    strata=pd.DataFrame({'fold':fold,'city':d.city,'seller':d.seller_type,'old':d.reg_year.le(2011),
                         'km_missing':km.isna(),'price_bin':pd.cut(price,[0,50000,150000,np.inf],labels=False)})
    def contrast(flag,eligible):
        tmp=strata.copy(); tmp['flag']=flag; tmp['r']=r11; tmp['loss']=abs(r11)
        rows=[]
        for j in range(1,6):
            sub=tmp[flex & np.asarray(eligible,bool) & (fold==j)]
            total=weight=loss=0.; covered=0
            for _,g in sub.groupby(['city','seller','old','km_missing','price_bin'],observed=True):
                v=g[g.flag]; w=g[~g.flag]
                if min(len(v),len(w))<3: continue
                wt=min(len(v),len(w)); weight+=wt; covered+=len(g)
                total+=wt*(v.r.median()-w.r.median()); loss+=wt*(v.loss.mean()-w.loss.mean())
            rows.append(dict(fold=j,covered=covered,weight=weight,
                             median_residual_difference=total/weight if weight else None,
                             mae_difference=loss/weight if weight else None))
        return rows
    result['conditional']={}
    for key,flag in flags.items():
        eligible=km.notna() if key.startswith('km_round') else np.ones(len(d),bool)
        m=np.asarray(flag & eligible,bool)&flex; other_m=np.asarray(~flag & eligible,bool)&flex
        result['conditional'][key]=dict(n_true=int(m.sum()),n_false=int(other_m.sum()),
            true=describe(m) if m.any() else None,false=describe(other_m) if other_m.any() else None,
            folds=contrast(flag,eligible))
    missing=['version','km','fuel','body_type','color','seats','doors','service_history']
    patterns=d[missing].isna().astype(int).astype(str).agg(''.join,axis=1).value_counts()
    result['missingness']={'fields':missing,'patterns':len(patterns),'top_counts':patterns.head(10).tolist()}
    result['seconds']=time.perf_counter()-start
    (OUT/'diagnostic.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print('Diagnostic terminé',round(result['seconds'],2),'s')


if __name__=='__main__': main()
