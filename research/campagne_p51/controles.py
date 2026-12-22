"""Contrôles descriptifs supplémentaires de P51, sans entraînement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .diagnostic import ROOT, OUT, corr

d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
    fold,s9,s11=z['fold'].copy(),z['s9'].copy(),z['adaptive'].copy()
price=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
r=d.discount.to_numpy()-s11
flex=d.price_firm.eq(0).to_numpy()
base=pd.DataFrame({'fold':fold,'city':d.city,'old':d.reg_year.le(2011),
                   'km_missing':d.km.isna(),'price_bin':pd.cut(price,[0,50000,150000,np.inf],labels=False),
                   'seller_type':d.seller_type,'r':r,'loss':abs(r)})


def contrast(flag,eligible):
    tmp=base.assign(flag=np.asarray(flag,bool))
    result=[]
    for j in range(1,6):
        x=tmp[flex & np.asarray(eligible,bool) & (fold==j)]
        total=weight=loss=0.; covered=0
        for _,g in x.groupby(['city','seller_type','old','km_missing','price_bin'],observed=True):
            a,b=g[g.flag],g[~g.flag]
            if min(len(a),len(b))<3: continue
            w=min(len(a),len(b)); weight+=w; covered+=len(g)
            total+=w*(a.r.median()-b.r.median()); loss+=w*(a.loss.mean()-b.loss.mean())
        result.append({'fold':j,'covered':covered,'weight':weight,'median_difference':total/weight if weight else None,
                       'mae_difference':loss/weight if weight else None})
    return result


# Rang de prix affiché dans le stock observé du vendeur, sans cible.
rank=np.full(len(d),np.nan); count=np.zeros(len(d),int)
for j in range(1,6):
    train=d[fold!=j]; q=d[fold==j]
    pools={k:np.sort(price.loc[v.index].to_numpy()) for k,v in train.groupby('seller_id')}
    for ix,row in q.iterrows():
        ref=pools.get(row.seller_id,np.array([])); count[ix]=len(ref)
        if len(ref)>=5:
            rank[ix]=(np.searchsorted(ref,price.iloc[ix],side='left')+
                      np.searchsorted(ref,price.iloc[ix],side='right'))/(2*len(ref))
eligible=(d.seller_type.eq('dealer').to_numpy() & np.isfinite(rank))
lo=eligible & (rank<=.25); hi=eligible & (rank>=.75)
ext=lo|hi
out={'inventory':{'dealer_flexible_eligible':int((eligible&flex).sum()),'low':int((lo&flex).sum()),
                  'high':int((hi&flex).sum()),'low_median_r':float(np.median(r[lo&flex])),
                  'high_median_r':float(np.median(r[hi&flex])),
                  'high_minus_low':contrast(hi,ext)},
     'color_missing':contrast(d.color.isna(),np.ones(len(d),bool)),
     'color_missing_by_km':{str(m):contrast(d.color.isna(),d.km.isna().eq(m)) for m in (False,True)},
     'inventory_rank_coverage_by_fold':[int((eligible&flex&(fold==j)).sum()) for j in range(1,6)]}

# Paires proches de vendeurs différents, même pli, caractéristiques grossières identiques.
rows=[]
for j in range(1,6):
    aa=[]; bb=[]
    for _,g in d[flex & (fold==j)].groupby(['city','seller_type']):
        ix=g.index.to_numpy(); a,b=np.triu_indices(len(ix),1); a,b=ix[a],ix[b]
        keep=(d.seller_id.to_numpy()[a]!=d.seller_id.to_numpy()[b]) & (d.km.isna().to_numpy()[a]==d.km.isna().to_numpy()[b])
        keep &= (d.reg_year.le(2011).to_numpy()[a]==d.reg_year.le(2011).to_numpy()[b])
        bins=base.price_bin.to_numpy(); keep &= bins[a]==bins[b]
        aa.extend(a[keep]); bb.extend(b[keep])
    a,b=np.array(aa,dtype=int),np.array(bb,dtype=int)
    dist=np.hypot(d.lat.to_numpy()[a]-d.lat.to_numpy()[b],d.lon.to_numpy()[a]-d.lon.to_numpy()[b])
    v=abs(dist)<.01; a,b=a[v],b[v]
    def sym(x): return corr(np.r_[x[a],x[b]],np.r_[x[b],x[a]])
    rows.append({'fold':j,'pairs':len(a),'s9_corr':sym(d.discount.to_numpy()-s9),'s11_corr':sym(r)})
out['matched_close_pairs']=rows
(OUT/'controles.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
print('Contrôles terminés')
