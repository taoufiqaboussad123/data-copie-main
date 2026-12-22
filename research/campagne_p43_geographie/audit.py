"""Diagnostic spatial et règle arithmétique sur archives hors pli, sans réentraînement."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
R=D.parents[1]
assert hashlib.sha256((R/'data/train.csv').read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
t,u=[pd.read_csv(R/'data'/f'{k}.csv',usecols=lambda c:c!='n_messages') for k in ('train','test')]
q=np.load(R/'research/campagne_p42/oof_aligned.npz')
F=q['fold']
assert np.array_equal(q['id'],t.id) and np.array_equal(F[np.random.RandomState(220319).permutation(5000)],np.repeat(np.arange(1,6),1000))
assert np.array_equal(q['s9'],np.load(R/'research/campagne_p31/oof_aligned.npz')['s9'])
t['fold']=F
t['r']=t.discount-q['s9']
t['s']=np.sign(t.r)
t['p']=q['s9']
t['old']=t.reg_year.le(2011)
t['miss']=t.km.isna()
t['price']=pd.cut(t.price_mad.where(t.price_mad>=1000,t.price_mad*1000),[0,50000,150000,np.inf])
t['photo']=pd.cut(t.n_photos,[-1,2,5,10])
t['low']=t.discount.le(.3).astype(float)
t['high']=t.discount.ge(15).astype(float)
def distance(x,med):
    return np.hypot(x.lat-x.city.map(med.lat),x.lon-x.city.map(med.lon))
def design(ref,x):
    m=ref.groupby('city')[['lat','lon']].median()
    d=distance(x,m)
    hist=distance(ref,m)
    rank=pd.Series(index=x.index,dtype=float)
    for c,v in x.groupby('city'):
        a=np.sort(hist[ref.city.eq(c)])
        rank.loc[v.index]=np.searchsorted(a,d.loc[v.index])/len(a)
    return rank
t['rad']=pd.concat([design(t[F!=k],t[F==k]) for k in range(1,6)])
u['rad']=design(t,u)
t['q']=np.minimum(3,(4*t.rad).astype(int))
g=t[t.price_firm.eq(0)].copy()
def cor(d,c):
    return d.rad.corr(d[c]) if d[c].nunique()>1 else None
def within(d,keys):
    h=d.groupby(keys,observed=True,dropna=False)
    mask=h.rad.transform('size')>=2
    a=d[['rad','s','r']]-h[['rad','s','r']].transform('mean')
    return [int(mask.sum()),cor(a[mask],'s'),cor(a[mask],'r')]
def oracle(d,keys):
    floor=0
    for _,h in d.groupby(keys,observed=True):
        a=np.sort(h.r);m=len(a)//2
        floor+=a[len(a)-m:].sum()-a[:m].sum()
    return (d.r.abs().sum()-floor)/len(t)
o={'mae':t.r.abs().mean(),'national':cor(g,'s'),'ville':oracle(g,['city']),
   'quartiles':oracle(g,['city','q']),'cities':{},'test_q':np.bincount(np.minimum(3,(4*u.rad).astype(int))).tolist()}
for c,h in g.groupby('city'):
    o['cities'][c]=dict(n=len(h),rho=cor(h,'s'),rr=cor(h,'r'),
       folds=[cor(hh,'s') for _,hh in h.groupby('fold')],
       by_type={k:cor(hh,'s') for k,hh in h.groupby('seller_type')},
       assoc={k:cor(h,k) for k in ['low','high','old','miss','n_photos','reg_year']},
       ajust=within(h,['fold','seller_type','old','miss','price']),
       effort=within(h,['fold','seller_type','old','photo','service_history']),
       quartiles=h.groupby('q').agg(n=('s','size'),y=('discount','median'),pred=('p','median'),
         residu=('r','median'),biais=('r','mean'),signe=('s','mean'),low=('low','mean')).to_dict('index'))
# Paires strictement dans le même pli et la même ville, vendeurs différents.
pairs=[]
for _,h in g.groupby(['fold','city']):
    i,j=np.triu_indices(len(h),1)
    i,j=h.index.to_numpy()[i],h.index.to_numpy()[j]
    keep=t.seller_id.to_numpy()[i]!=t.seller_id.to_numpy()[j]
    pairs.extend(zip(i[keep],j[keep]))
i,j=np.array(pairs).T
def delta(c):
    v=t[c].to_numpy()
    return v[i]-v[j]
d=np.hypot(delta('lat'),delta('lon'))
def equal(c):
    v=t[c].to_numpy()
    return v[i]==v[j]
def pc(v,m):
    a,b=v[i[m]],v[j[m]]
    mu=(a.mean()+b.mean())/2
    return ((a*b).mean()-mu**2)/(((a*a).mean()+(b*b).mean())/2-mu**2)
o['pairs']={}
for key,m in [('toutes',np.ones(len(i),bool)),('comparables',equal('seller_type')&equal('old')&equal('miss')&equal('price'))]:
    rows=[]
    for lo,hi in [(0,.01),(.01,.03),(.03,.06),(.06,2)]:
        idx=m&(d>=lo)&(d<hi)
        rows.append(dict(n=int(idx.sum()),s=pc(t.s.to_numpy(),idx),r=pc(t.r.to_numpy(),idx)))
    o['pairs'][key]=rows
# Contrôle géographique, réponses et sorties figées, aucune correction apprise.
o['distance']={}
for tag,mask in {'tous':d>=0,'anneau':equal('q'),'autre_marque':~equal('make'),
                 'autre_mois':~equal('post_month'),'prives':equal('seller_type')&(t.seller_type.to_numpy()[i]=='private'),
                 **{f'pli{f}':F[i]==f for f in range(1,6)}}.items():
    o['distance'][tag]=[]
    for lo,hi in [(0,.005),(.005,.01),(.01,.03),(.03,.06),(.06,2)]:
        m=mask&(d>=lo)&(d<hi)
        o['distance'][tag].append([int(m.sum()),pc(t.r.to_numpy(),m),pc(t.s.to_numpy(),m)])
def permut(cols):
    # Conservation des liens entre les deux erreurs d'une même annonce
    keys=pd.factorize(pd.MultiIndex.from_frame(g[cols]))[0]
    rng=np.random.default_rng(430043)
    order=np.argsort(keys)
    m=d<.01
    rows=[]
    vals=t[['r','s']].to_numpy()
    for _ in range(999):
        v=vals.copy()
        v[g.index[order]]=vals[g.index[np.argsort(keys+rng.random(len(keys)))]]
        rows.append([pc(v[:,j],m) for j in (0,1)])
    return np.quantile(rows,[.025,.5,.975],axis=0).tolist()
o['nul']=permut(['city','fold','seller_type','old','miss','price'])
o['nul_anneau']=permut(['city','fold','seller_type','old','q'])
o['concentration']={}
for k in ['s','r']:
    o['concentration'][k]=[pc(t[k].to_numpy(),(d<.01)&(t.city.to_numpy()[i]!=c)) for c in sorted(g.city.unique())]
o['n_couvert']=int(len(np.unique(np.r_[i[d<.01],j[d<.01]])))
o['effectifs_test']={}
for name,h in [('test',u),('oof',g)]:
    counts=[]
    for c,hc in h.groupby('city'):
        ref=g[g.city==c]
        dist=np.hypot(hc.lat.to_numpy()[:,None]-ref.lat.to_numpy(),hc.lon.to_numpy()[:,None]-ref.lon.to_numpy())
        mask=hc.seller_id.to_numpy()[:,None]!=ref.seller_id.to_numpy()
        if name=='oof':mask &= hc.fold.to_numpy()[:,None]!=ref.fold.to_numpy()
        counts.extend(((dist<.01)&mask).sum(1))
    o['effectifs_test'][name]=[len(counts),int(np.median(counts)),int(sum(np.array(counts)>=5)),int(sum(np.array(counts)>=10))]
o['voisins']={}
for radius in [.01,.02]:
    parts=[]
    for (fold,c),h in g.groupby(['fold','city']):
        a=g[(g.city==c)&(g.fold!=fold)]
        dist=np.hypot(h.lat.to_numpy()[:,None]-a.lat.to_numpy(),h.lon.to_numpy()[:,None]-a.lon.to_numpy())
        m=(dist<radius)&(h.seller_id.to_numpy()[:,None]!=a.seller_id.to_numpy())
        feats=a[['low','discount','high']].to_numpy()
        z=m.astype(float)@feats/np.maximum(1,m.sum(1))[:,None]-feats.mean(0)
        parts.append(h.assign(n=m.sum(1),l=z[:,0],y=z[:,1],h=z[:,2]))
    frame=pd.concat(parts)
    out={}
    assert set(frame.index)==set(g.index) and frame.index.is_unique
    # Contraste exploratoire déterministe. Les fermes et les zones sans voisin restent inchangées.
    offset=.5*frame.y*frame.n/(frame.n+5)
    gain=frame.r.abs()-(frame.discount-(frame.p+offset).clip(0,100)).abs()
    gain=gain.reindex(t.index,fill_value=0)
    v=gain.groupby(t.city).sum()
    out['regle']=dict(mae=o['mae']-gain.mean(),gain=gain.mean(),
        plis=gain.groupby(F).mean().tolist(),ville=gain.groupby(t.city).mean().to_dict(),
        types=gain.groupby(t.seller_type).mean().to_dict(),
        cout_sans_une_ville=((gain.sum()-v)/(len(t)-t.city.value_counts())).to_dict(),
        sans_km=gain[t.km.isna()].mean(),avec_km=gain[t.km.notna()].mean())
    for k,sel in [('ensemble',frame.n>=5),('particulier',(frame.n>=5)&frame.seller_type.eq('private')),
                  ('pro',(frame.n>=5)&frame.seller_type.eq('dealer'))]:
        h=frame[sel]
        out[k]=dict(n=len(h),r=h.y.corr(h.r),s=h.y.corr(h.s),low=h.l.corr(h.s),high=h.h.corr(h.s),
                    par_pli=[v.y.corr(v.s) for _,v in h.groupby('fold')],
                    par_ville={c:v.y.corr(v.s) for c,v in h.groupby('city')})
        keys=['fold','city','seller_type','old','miss','price']
        sub=h[['y','r','s']]-h.groupby(keys,observed=True)[['y','r','s']].transform('mean')
        out[k]['ajuste']=[sub.y.corr(sub.r),sub.y.corr(sub.s)]
        out[k]['quintiles']=h.groupby(pd.qcut(h.y,5,duplicates='drop'),observed=True).agg(n=('r','size'),med=('r','median'),mean=('r','mean'),sign=('s','mean')).to_numpy().tolist()
    o['voisins'][str(radius)]=out
from scipy.spatial import cKDTree
def replay(p,fold,coords,radius=.02):
    pred=p.copy()
    for c,h in g.groupby('city'):
        ix=h.index.to_numpy()
        sets=cKDTree(coords[ix]).query_pairs(radius,output_type='ndarray')
        i,j=ix[sets[:,0]],ix[sets[:,1]]
        keep=(fold[i]!=fold[j])&(t.seller_id.to_numpy()[i]!=t.seller_id.to_numpy()[j])
        keep &= np.hypot(*(coords[i]-coords[j]).T)<radius
        i,j=i[keep],j[keep]
        a,b=np.r_[i,j],np.r_[j,i]
        n=np.bincount(a,minlength=len(t))
        for f in range(1,6):
            mu=t.discount.to_numpy()[ix[fold[ix]!=f]].mean()
            m=fold[a]==f
            change=np.bincount(a[m],weights=t.discount.to_numpy()[b[m]]-mu,minlength=len(t))
            pred+=.5*change/(n+5)
    gain=np.abs(t.discount-p)-np.abs(t.discount-np.clip(pred,0,100))
    return dict(base=np.mean(abs(t.discount-p)),gain=gain.mean(),plis=gain.groupby(fold).mean().tolist())
xy=t[['lat','lon']].to_numpy()
old=np.load(R/'research/campagne_p21/p21a_fixed_oof.npz')
assert np.array_equal(old['idx'],np.arange(5000)) and np.array_equal(old['fold'][np.random.RandomState(170319).permutation(5000)],np.repeat(np.arange(1,6),1000))
o['S8']=replay(old['A_D_50_50'],old['fold'],xy)
for rad in [.01,.02]:
    assert abs(replay(q['s9'],F,xy,rad)['gain']-o['voisins'][str(rad)]['regle']['gain'])<1e-10
rng=np.random.default_rng(430100)
gains=[]
for _ in range(39):
    x=xy.copy()
    for _,h in g.groupby(['city','fold','seller_type']):
        x[h.index]=xy[rng.permutation(h.index)]
    gains.append(replay(q['s9'],F,x)['gain'])
o['placebo']=gains
(D/'diagnostic.json').write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item()),encoding='utf8')
