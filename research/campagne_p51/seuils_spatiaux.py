"""Dépendance descriptive des seuils, sans modèle ajusté."""
import json
import numpy as np
import pandas as pd
from .diagnostic import ROOT, OUT, corr

d=pd.read_csv(ROOT/'data/train.csv',usecols=lambda c:c!='n_messages')
with np.load(ROOT/'research/campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['id'],d.id.to_numpy(dtype=str))
    f,s9,s11=z['fold'].copy(),z['s9'].copy(),z['adaptive'].copy()
price=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
x=pd.DataFrame({'fold':f,'city':d.city,'seller':d.seller_type,'old':d.reg_year.le(2011),
                'km':d.km.isna(),'price':pd.cut(price,[0,50000,150000,np.inf],labels=False),
                'zero':d.discount.eq(0).astype(float),'small':d.discount.le(.3).astype(float),
                'large':d.discount.ge(15).astype(float),'sign':np.sign(d.discount-s11),
                'residual':d.discount-s11})
cols=['zero','small','large','sign','residual']
keys=['fold','city','seller','old','km','price']
flex=d.price_firm.eq(0)
center=x[cols]-x[flex].groupby(keys,observed=True)[cols].transform('mean').reindex(x.index)
out={}
for j in range(1,6):
    pairs=[]
    for _,g in x[flex & (f==j)].groupby(['city','seller','old','km','price'],observed=True):
        ix=g.index.to_numpy(); a,b=np.triu_indices(len(ix),1); a,b=ix[a],ix[b]
        keep=d.seller_id.to_numpy()[a]!=d.seller_id.to_numpy()[b]
        pairs.append(np.column_stack([a[keep],b[keep]]))
    a,b=np.concatenate(pairs).T
    dist=np.hypot(d.lat.to_numpy()[a]-d.lat.to_numpy()[b],d.lon.to_numpy()[a]-d.lon.to_numpy()[b])
    out[str(j)]={}
    for name,m in [('near',(dist>0)&(dist<.01)),('far',(dist>=.03)&(dist<.06))]:
        u,v=a[m],b[m]
        out[str(j)][name]={'pairs':len(u)}
        for c in cols:
            w=center[c].to_numpy(); out[str(j)][name][c]=corr(np.r_[w[u],w[v]],np.r_[w[v],w[u]])
(OUT/'seuils_spatiaux.json').write_text(json.dumps(out,indent=2),encoding='utf8')
