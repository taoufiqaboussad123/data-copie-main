"""P68. Descriptifs et contrôles négatifs, sans estimateur ni requête réseau."""
import numpy as np,pandas as pd
from pathlib import Path
import hashlib,json
out=Path(__file__).resolve().parent
root=out.parents[1]
def save(df,name):
    df.to_csv(out/(name+'.csv'),float_format='%.9f',index=False)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((root/'research/campagne_p46/submission11_manifest.json').read_text(encoding='utf8'))
for name,digest in manifest['sha256'].items():
    if name.startswith('data/') or name.endswith('.py') or name.startswith('submissions/'):
        assert sha(root/name)==digest

r=root/'research'
def read(split):
    return pd.read_csv(root/'data'/f'{split}.csv',usecols=lambda x:x not in ['id','seller_id','n_messages'])
t=read('train'); test=read('test')
def norm(d):
    d['price']=d.price_mad.where(d.price_mad>=1000,d.price_mad*1000)
    d['motor']=d.engine_l.where(d.engine_l<=10,d.engine_l/1000)
    d['absent']=d.km.isna()
    d['old']=d.reg_year<=2011
    d['private']=d.seller_type.eq('private')
    d['lp']=np.log(d.price)
    d['cohort']=pd.cut(d.reg_year,[0,2005,2011,2015,2020])
for d in [t,test]:norm(d)
with np.load(r/'campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
    t['fold']=z['fold']; t['s11']=z['adaptive']; t['s9']=z['s9']
assert set(t.fold)=={1,2,3,4,5} and (t.fold.value_counts().sort_index().values==1000).all() and len(t)==5000
for j in range(1,6):
    with np.load(r/f'campagne_p22/fold_{j}.npz',allow_pickle=False) as z:
        assert np.array_equal(z['idx'],np.flatnonzero(t.fold==j))
        for c,k in [('s8','s8'),('p22','shared'),('p0','p0_shared'),('pm','pm_shared')]:
            t.loc[t.fold==j,c]=z[k]
assert np.allclose(.75*t.s8+.25*t.p22,t.s9,atol=1e-12,rtol=0)
t['L']=t.p0+(1-t.p0)*t.pm
t['y']=t.discount
t['e']=t.y-t.s11
t['loss']=abs(t.e)
t['e9']=t.y-t.s9
t['delta']=t.s11-t.s9
t['gain']=abs(t.e9)-t.loss
t['sign']=np.sign(t.e)
t['zero']=t.y==0
t['atom']=t.y==.3
t['low']=t.y<=.3
t['large']=t.y>=15
t['pos']=t.y.where(t.y>.3)
t['common']=((t.y-t.s8)*t.e>0)&((t.y-t.p22)*t.e>0)
assert abs(t.loss.mean()-2.9908415624)<1e-9
f=t[t.price_firm==0].copy()
worst=f.sort_values('loss',ascending=False,kind='stable').head(100)
f['top']=f.index.isin(worst.index)

assert len(f)==3794 and f.loss.nlargest(101).iloc[-1]<worst.loss.min()
assert (t.delta[t.price_firm.eq(1)]==0).all()
assert np.isfinite(t[['e','s9','s11','s8','p22']]).all().all()
w=worst.copy()
w.insert(0,'rang',np.arange(1,101))
save(w[['rang','fold','seller_type','city','make','model','reg_year','km','price','motor','service_history','n_photos','y','s8','p22','s9','s11','delta','e','loss','gain','common']],'top100_negociables')
def describe(h):
    return dict(n=len(h),mae=h.loss.mean(),contribution=h.loss.sum()/len(t),gain=h.gain.mean(),
                signed=h.e.mean(),med=h.e.median(),under=int((h.e>0).sum()),over=int((h.e<0).sum()),
                y_med=h.y.median(),pred_med=h.s11.median(),zero=int(h.zero.sum()),atom=int(h.atom.sum()),
                high=int(h.large.sum()),without_km=int(h.absent.sum()),old=int(h.old.sum()),
                common=int(h.common.sum()),positive_med=h.pos.median(),improved=int((h.gain>0).sum()))
summaries=[]
for group,h in [('total',t),('firm',t[t.price_firm==1]),('flex',f),('top100',w),('low100',w[w.e<0]),('high100',w[w.e>0]),('others',f[~f.top])]:
    summaries.append(dict(group=group,**describe(h)))
for col in ['zero','atom','large','private','fold','city']:
    for k,h in f.groupby(col):
        summaries.append(dict(group=f'{col}={k}',**describe(h)))
save(pd.DataFrame(summaries),'segments')
pops=[]
for names,h in f.groupby(['seller_type','old','absent']):
    pops.append(dict(zip(['seller','old_flag','absent'],names))|dict(count100=int(h.top.sum()),rate100=h.top.mean(),**describe(h)))
save(pd.DataFrame(pops),'risques')
save(pd.DataFrame([dict(fold=j,mae9=abs(g.e9).mean(),top=int((w.fold==j).sum()),**describe(g)) for j,g in t.groupby('fold')]),'plis')
# Calcul d'un plafond sur des groupes entièrement définis avant observation de Y.
def ceiling(h):
    a=np.sort(h.e.values); m=len(a)//2
    return (abs(a).sum()-(a[len(a)-m:].sum()-a[:m].sum()))/len(t)
info=dict(oof_sha=sha(r/'campagne_p45/oof_aligned.npz'),train_sha=sha(root/'data/train.csv'),test_sha=sha(root/'data/test.csv'),
          seuil100=w.loss.min(),rang101=f.loss.nlargest(101).iloc[-1],share100=w.loss.sum()/t.loss.sum(),
          share100flex=w.loss.sum()/f.loss.sum(),rank_s9_overlap=len(w.index.intersection(f.e9.abs().nlargest(100).index)),
          oracle8groups=sum(ceiling(h) for _,h in f.groupby(['private','old','absent'])),
          oracle100_interpolation=np.minimum(w.loss,np.maximum(0,np.maximum(w[['s8','p22','s11']].min(axis=1)-w.y,w.y-w[['s8','p22','s11']].max(axis=1)))).mean(),
          sign_agreement=int(f.common.sum()),loss_agreement=f.loc[f.common,'loss'].sum()/len(t))
# Comparer la géométrie accessible dans les plis à celle du test à effectif égal.
# Aucune réponse utilisée. Pas de filtrage par identité, donc borne de couverture.
def coverage(ref,q,tag,fold):
    res=[]
    for name,h in q[q.price_firm.eq(0)].groupby('city'):
        v=ref[ref.price_firm.eq(0)&ref.city.eq(name)]
        ds=np.hypot(h.lat.to_numpy()[:,None]-v.lat.to_numpy(),h.lon.to_numpy()[:,None]-v.lon.to_numpy())
        ds.sort(axis=1)
        res.append(pd.DataFrame(dict(query=tag,fold=fold,city=name,k001=(ds<.01).sum(axis=1),k004=(ds<.04).sum(axis=1),r1=ds[:,0],r20=ds[:,19])))
    return pd.concat(res,ignore_index=True)
blocks=[coverage(t,test,'test5000',0)]
for j in range(1,6):
    ref=t[t.fold.ne(j)]
    blocks.extend([coverage(ref,t[t.fold.eq(j)],'validation4000',j),coverage(ref,test,'test4000',j)])
geo=pd.concat(blocks,ignore_index=True)
cover=[]
for tag,h in geo.groupby('query'):
    for city,q in [('toutes',h),*list(h.groupby('city'))]:
        cover.append(dict(tag=tag,city=city,n=len(q),atleast1_001=(q.k001>0).mean(),atleast20_004=(q.k004>=20).mean(),median1=q.r1.median(),median20=q.r20.median()))
save(pd.DataFrame(cover),'couverture')
# Paires non ordonnées dans le même pli de développement
def pairs(h,keys):
    chunks=[]
    for ix in h.groupby(keys,observed=True).indices.values():
        a,b=np.triu_indices(len(ix),1)
        chunks.append(np.column_stack([ix[a],ix[b]]))
    return np.vstack(chunks).T
# Association symétrique sur les paires du même pli et de la même ville.
# Les particuliers sont le diagnostic principal pour écarter le vendeur répété.
def field(h,label):
    h=h.copy()
    h['ra']=h.atom-(1-h.p0)*h.pm
    h['rz']=h.zero-h.p0
    h['pos_err']=h.e.where(h.y>0)
    h['cont_err']=h.e.where(h.y>.3)
    h['cont_y']=h.y.where(h.y>.3)
    names=['lp','reg_year','absent','zero','atom','large','y','e9','e','sign','ra','rz','pos_err','cont_err','cont_y']
    x=h[names].astype(float)
    x=(x-x.groupby(h.city).transform('mean')).to_numpy()
    i,j=pairs(h,['fold','city'])
    ds=np.hypot(h.lat.to_numpy()[i]-h.lat.to_numpy()[j],h.lon.to_numpy()[i]-h.lon.to_numpy()[j])
    close=(ds>0)&(ds<.01)
    far=(ds>=.03)&(ds<.06)
    def corr(a,b):
        return 2*np.nansum(a*b,axis=0)/np.nansum(np.where(np.isfinite(a+b),a*a+b*b,np.nan),axis=0)
    def line(mask,key):
        a,b=x[i[mask]],x[j[mask]]
        return dict(sample=label,group=key,n=len(a),distinct=len(np.unique(np.r_[i[mask],j[mask]])),
                    cont_pairs=int(np.isfinite(a[:,-1]+b[:,-1]).sum()),**dict(zip(names,corr(a,b))))
    result=[line(close,'proche'),line(far,'loin'),line((ds>=.01)&(ds<.02),'intermediaire')]
    for k in range(1,6):
        result.append(line(close&(h.fold.to_numpy()[i]==k),'pli_'+str(k)))
    for city in h.city.unique():
        result.append(line(close&(h.city.to_numpy()[i]!=city),'sans_'+city))
    if label=='prive':
        # Placebo spatial conditionnel, OOF figées. Permutation des positions
        # entre particuliers comparables. Les cinq plis restent inchangés.
        rng=np.random.default_rng(680123)
        blocks=list(h.groupby(['city','fold','old','absent']).indices.values())
        idx=np.arange(len(h)); vals=[]
        left=i[close]; right=j[close]
        for _ in range(499):
            for group in blocks:
                if len(group)>1:idx[group]=rng.permutation(group)
            vals.append(corr(x[idx[left]],x[idx[right]]))
        observed=corr(x[left],x[right])
        save(pd.DataFrame(dict(variable=names,observed=observed,q025=np.quantile(vals,.025,axis=0),q975=np.quantile(vals,.975,axis=0),
                               exceedances=(abs(np.asarray(vals))>=abs(observed)).sum(axis=0))),'placebo')
        # Contrastes descriptifs à l'intérieur des paires, sans prédiction.
        cross=[]
        for tag,mask in [('proche',close),('loin',far)]:
            a=np.r_[i[mask],j[mask]];b=np.r_[j[mask],i[mask]]
            anchors=h.iloc[a].reset_index(drop=True)
            targets=h.iloc[b].reset_index(drop=True)
            for status,z in [('0',anchors.zero),('0.3',anchors.atom),('sup',anchors.y>.3)]:
                v=targets[z]
                cross.append(dict(bin=tag,neighbour=status,n=len(v),prop0=v.zero.mean(),prop03=v.atom.mean(),large=v.large.mean(),median_above03=v.pos.median(),mean_e=v.e.mean(),sign=v.sign.mean()))
        save(pd.DataFrame(cross),'canaux')
    return result
spatial=pd.DataFrame(field(f[f.private],'prive')+field(f,'ensemble'))
save(spatial,'espace')
def order_status(ref,query,keys):
    pool=ref.groupby(keys,dropna=False).price.apply(lambda s:np.sort(s.to_numpy())).to_dict()
    res=[]
    for values in query[keys+['price']].itertuples(index=False,name=None):
        a=pool.get(values[:-1])
        p=values[-1]
        if a is None:
            res.append((0,np.nan,np.nan,np.nan));continue
        n=len(a); mid=(a.searchsorted(p)+a.searchsorted(p,'right'))/(2*n)
        res.append((n,mid,np.log(p)-np.log(a).mean(),np.log(a).std()))
    return pd.DataFrame(res,index=query.index,columns=['support','rankprice','gap','spread'])
def order(keys):
    a=pd.concat([order_status(t[t.fold.ne(j)],f[f.fold.eq(j)],keys) for j in range(1,6)])
    h=f.join(a)
    h['band']=np.select([h.rankprice.le(.25),h.rankprice.ge(.75)],['low','upper'],'mid')
    return h

tables=[]
for kind,keys in [('large',['make','model','reg_year']),('strict',['make','model','reg_year','fuel','motor'])]:
    a=order(keys)
    b=order_status(t,test[test.price_firm==0],keys)
    for k in [2,3]:
        good=a[a.support>=k]
        info[kind+str(k)]=[len(good),int((b.support>=k).sum())]
        for subset,h in [('all',good),*list(good.groupby('fold'))]:
            for band,g in h.groupby('band'):
                tables.append(dict(keys=kind,minimum=k,slice=subset,band=band,sg=g.sign.mean(),**describe(g)))
save(pd.DataFrame(tables),'rangs')
# Paires de villes distinctes et même type de vendeur, orientées par prix.
comparisons=[]
for label,keys in [('large',['make','model','reg_year']),('strict',['make','model','reg_year','fuel','motor'])]:
    i,j=pairs(f,keys)
    x=f.lp.to_numpy()
    a=np.where(x[i]>x[j],i,j); b=np.where(x[i]>x[j],j,i)
    sel=(x[a]!=x[b])&(f.city.values[a]!=f.city.values[b])&(f.private.values[a]==f.private.values[b])
    gap=x[a]-x[b]
    dist=abs(f.km.values[a]-f.km.values[b])
    for group,ok in [('proches',dist<=30000),('distants',dist>30000),('un_absent',f.absent.values[a]!=f.absent.values[b]),('deux_absents',f.absent.values[a]&f.absent.values[b])]:
        for same,sub in [('tous',sel),('meme_pli',sel&(f.fold.values[a]==f.fold.values[b]))]:
            for size,chosen in [('petit',gap<.1),('grand',gap>.22),('tous',gap>0)]:
                z=ok&sub&chosen
                if not z.any():continue
                h=f.iloc[a[z]].reset_index(drop=True);l=f.iloc[b[z]].reset_index(drop=True)
                comparisons.append(dict(keys=label,km=group,fold=same,gap=size,n=len(h),distinct=len(np.unique(np.r_[a[z],b[z]])),
                                   models=h.groupby(['make','model']).ngroups,more=(h.y>l.y).mean(),equal=(h.y==l.y).mean(),
                                   diff_y=(h.y-l.y).mean(),diff_pred=(h.s11-l.s11).mean(),diff_e=(h.e-l.e).mean(),diff_sign=(h.sign-l.sign).mean(),
                                   zero_high=h.zero.mean(),zero_low=l.zero.mean(),atom_high=h.atom.mean(),atom_low=l.atom.mean()))
save(pd.DataFrame(comparisons),'paires')
(out/'controles.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
# Éviter d'attribuer à une concentration dans une seule ville l'effet de proximité.
q=f[f.private].copy()
ii,jj=pairs(q,['city','fold'])
dx=q.lat.values[ii]-q.lat.values[jj]
dy=q.lon.values[ii]-q.lon.values[jj]
dist=np.hypot(dx,dy)
oriented=pd.DataFrame({'i':np.r_[ii,jj],'j':np.r_[jj,ii],'distance':np.r_[dist,dist]})
oriented=oriented[oriented.distance.gt(0)&oriented.distance.lt(.01)]
source=q.iloc[oriented.i].reset_index(drop=True)
target=q.iloc[oriented.j].reset_index(drop=True)
outcomes=target[['sign','e','zero','atom','large','city','fold','old','absent']].copy()
outcomes['other_atom']=source.atom
outcomes['position']=oriented.j.to_numpy()
outcomes=outcomes[~source.zero]
def standardized(sub,fields):
    g=sub.groupby(fields+['other_atom'],observed=True)
    size=g.size().unstack().dropna()
    weights=size.min(axis=1)
    stats=dict(cells=len(size),weight=int(weights.sum()))
    for c in ['sign','e','zero','atom','large']:
        v=g[c].mean().unstack().loc[size.index]
        stats[c+'_gap']=np.average(v[True]-v[False],weights=weights)
    return stats
contrasts=[]
for k,h in [('all',outcomes),*list(outcomes.groupby('fold'))]:
    contrasts.append(dict(fold=k,**standardized(h,['city','old','absent'])))
save(pd.DataFrame(contrasts),'contrastes')
# Figure descriptive, aucun ajustement.
def graph():
    ss=spatial.loc[spatial['sample']=='prive'].set_index('group')
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="425" viewBox="0 0 940 425" role="img"><title>Ressemblance entre particuliers négociables</title>',
         '<rect width="940" height="425" rx="15" fill="#f1f5f9"/><g font-family="Segoe UI, Arial, sans-serif" fill="#142d42">',
         '<text x="24" y="37" font-size="22" font-weight="bold">Deux petites remises, deux géographies différentes</text>',
         '<text x="24" y="66" font-size="15">Indice de ressemblance centré par ville · particuliers négociables du même pli</text>']
    for x,label,color in [(26,'Proches · 1 418 paires','#00786e'),(320,'Éloignées · 25 409 paires','#aa521b')]:
        svg.append(f'<circle cx="{x+6}" cy="96" r="6" fill="{color}"/><text x="{x+21}" y="101" font-size="15">{label}</text>')
    def X(value):return 400+value*1200
    for tick in [-.1,0,.1,.2,.3,.4]:
        color='#697e94' if tick==0 else '#c5d0da'
        svg.append(f'<path d="M{X(tick)} 123 V388" stroke="{color}"/><text x="{X(tick)}" y="407" text-anchor="middle" font-size="14">{str(tick).replace(".",",")}</text>')
    for j,(field,name) in enumerate([('zero','Remise nulle'),('atom','Remise de 0,3 %'),('ra','Erreur de probabilité du 0,3'),('e','Résidu S11'),('sign','Signe du résidu S11')]):
        y=151+52*j
        svg.append(f'<text x="24" y="{y+4}" font-size="16">{name}</text>')
        for row,offset,col in [('proche',-9,'#00786e'),('loin',9,'#aa521b')]:
            val=ss.loc[row,field]
            num=f'{val:+.3f}'.replace('.',',')
            svg.append(f'<circle cx="{X(val)}" cy="{y+offset}" r="5" fill="{col}"/><text x="{X(val)+10}" y="{y+offset+4}" font-size="13" fill="{col}">{num}</text>')
    (out/'espace.svg').write_text(''.join(svg)+'</g></svg>',encoding='utf8')
graph()
f['pred_group']=pd.cut(f.s11,[-1,.3,5,10,15,100])
save(pd.DataFrame([dict(seller=k[0],prediction=str(k[1]),top=int(h.top.sum()),**describe(h)) for k,h in f.groupby(['seller_type','pred_group'],observed=True)]),'previsions')
save(pd.DataFrame([dict(seller=k[0],underestimated=bool(k[1]),median_p0=h.p0.median(),median_L=h.L.median(),**describe(h)) for k,h in w.groupby(['seller_type',w.e>0])]),'types_extremes')
save(pd.DataFrame([dict(seller=k[0],firm=int(k[1]),**describe(h)) for k,h in t.groupby(['seller_type','price_firm'])]),'vendeurs')
