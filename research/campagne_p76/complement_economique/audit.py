"""Complément P76. Statistiques descriptives sur les cinq plis de développement."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
r=out.parents[1]
root=r.parent
path=root/'data/train.csv'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False,float_format='%.7f')
t=pd.read_csv(path,usecols=lambda x:x not in ['id','n_messages'])
# Clé de groupe anonyme, uniquement exclusion, comptages et diagnostic en blocs.
t['seller']=pd.factorize(t.pop('seller_id'))[0]
assert t.seller.min()>=0
y=t.pop('discount')
with np.load(r/'campagne_p45/oof_aligned.npz',allow_pickle=False) as z:
    fold=z['fold']; pred=z['adaptive']
with np.load(r/'campagne_p36/oof_aligned.npz',allow_pickle=False) as z:
    assert np.array_equal(z['idx'],np.arange(5000)) and np.array_equal(z['fold'],fold)
    assert np.array_equal(z['y'],y)
    aux={k:z[k].copy() for k in ['A','B','D']}
expected=np.empty(len(t),int)
expected[np.random.RandomState(220319).permutation(len(t))]=np.repeat(np.arange(1,6),1000)
assert np.array_equal(expected,fold)
assert abs(abs(y-pred).mean()-2.9908415624)<1e-9
t['P']=t.price_mad.where(t.price_mad>=1000,t.price_mad*1000)
t['E']=t.engine_l.where(t.engine_l<=10,t.engine_l/1000)
t['fields']=t[['km','service_history','version','color','doors','seats']].notna().sum(axis=1)
t['logical']=np.log1p(t.desc_length)
t['km_present']=t.km.notna().astype(float)
t['maint_present']=t.service_history.notna().astype(float)
t['version_present']=t.version.notna().astype(float)
t['maint_non']=t.service_history.eq('non')
t['private']=t.seller_type.eq('private')
keys=['city','make','model','fuel','body_type','gearbox','seller_type']
placebos={}
sample_rng=np.random.default_rng(761724)
for k in keys:t[k]=pd.factorize(t[k])[0]
a={k:t[k].to_numpy() for k in t.columns}
def eq(k,i,tr):
    return (a[k][tr]==a[k][i])&(a[k][i]>=0)
def rank(p,Q):
    return ((Q<p).sum()+.5*(Q==p).sum())/len(Q)
def market(i,ids,outside,city_size,all_size):
    p=a['P'][i]; Q=a['P'][ids]; n=len(ids); m=len(outside)
    row=dict(n=n,nout=m,city_n=city_size,rare=np.log((m+.5)/(all_size-city_size+1))-np.log((n+.5)/(city_size+1)))
    if m:
        row['rank_out']=rank(p,a['P'][outside])
        row['pcheap_out']=(a['P'][outside]<p).mean()
    if not n:return row
    sellers,cnt=np.unique(a['seller'][ids],return_counts=True)
    hhi=np.sum((cnt/n)**2)
    cheap=Q<p
    row.update(sellers=len(cnt),hhi=hhi,eff=1/hhi,repeat=(n*hhi-1)/(n-1) if n>1 else np.nan,
               cheaper=cheap.sum(),cheaper_sellers=len(np.unique(a['seller'][ids[cheap]])),
               rank_local=rank(p,Q),cheap_share=cheap.mean(),cheap10=(Q<=.90*p).mean(),
               iqr=np.subtract(*np.quantile(np.log(Q),[.75,.25])),rel=np.log(p)-np.median(np.log(Q)),
               prop_other_model=1-np.mean((a['make'][ids]==a['make'][i])&(a['model'][ids]==a['model'][i])))
    if m:
        row['rank_diff']=row['rank_local']-row['rank_out']
        row['excess']=cheap.mean()-row['pcheap_out']
    return row

# Aucun prix de requête ni aucune remise dans la sélection de produits.
def describe(i,pool):
    tr=pool[a['seller'][pool]!=a['seller'][i]]
    assert i not in tr and np.all(fold[tr]!=fold[i])
    city=eq('city',i,tr); model=eq('make',i,tr)&eq('model',i,tr)
    age=abs(a['reg_year'][tr]-a['reg_year'][i])
    fuel=eq('fuel',i,tr); body=eq('body_type',i,tr); box=eq('gearbox',i,tr)
    size=abs(np.log(a['E'][tr]/a['E'][i]))<=np.log(1.25)
    km=abs(a['km'][tr]-a['km'][i])<=40000
    flex=a['price_firm'][tr]==0
    same=age<=3
    peer=body&fuel&same&size
    tech=peer&box
    contexts={'P76':model&same&flex,'modele':model&same,'strict':model&same&box&fuel&km,
              'fonction':tech,'fonction_km':tech&km,'fonction_mois':tech&eq('post_month',i,tr),
              'fonction_autre':tech&~model,'large':peer}
    rows=[]
    for label,ok in contexts.items():
        ids=tr[ok&city]; away=tr[ok&~city]
        rec=market(i,ids,away,int(city.sum()),len(tr)) if label!='P76' else market(i,ids,away,int((city&flex).sum()),int(flex.sum()))
        if label in ('fonction','modele','strict','fonction_mois','fonction_km'):
            # Dominance partielle : trois seules dimensions observables.
            for name,ix in [('here',ids),('else',away)]:
                eligible=ix[np.isfinite(a['km'][ix])&np.isfinite(a['km'][i])]
                cheap=eligible[(a['km'][eligible]<=a['km'][i])&(a['reg_year'][eligible]>=a['reg_year'][i])&(a['P'][eligible]<a['P'][i])]
                rec['eligible_'+name]=len(eligible)
                rec['dominant_'+name]=len(cheap) if len(eligible) else np.nan
                rec['domshare_'+name]=len(cheap)/len(eligible) if len(eligible) else np.nan
        if label=='fonction' and len(ids)>=5 and len(away)>=max(10,len(ids)):
            # Comparaison à effectif égal. Même nombre, choix sans remise ni prix.
            placebos[i]=[rank(a['P'][i],a['P'][sample_rng.choice(away,size=len(ids),replace=False)]) for _ in range(49)]
        rows.append(dict(i=i,scope=label,**rec))
    # Informations attendues pour même vendeur-type, âge, carburant et carrosserie.
    info=dict(i=i)
    for label,match in [('global',body&fuel&same&eq('seller_type',i,tr)),('local',body&fuel&same&eq('seller_type',i,tr)&city)]:
        ids=tr[match]
        info['n_'+label]=len(ids)
        if len(ids)<10:continue
        for k in ['n_photos','logical','title_length','fields','km_present','maint_present','version_present']:
            v=a[k][ids]
            ref=np.mean(v) if k.endswith('present') else np.median(v)
            info[k+'_'+label]=a[k][i]-ref
    return rows,info

rows=[];signal=[]
for j in range(1,6):
    pool=np.flatnonzero(fold!=j)
    for i in np.flatnonzero((fold==j)&t.price_firm.eq(0)):
        h,z=describe(i,pool);rows.extend(h);signal.append(z)

# Joindre les cibles seulement après construction des références.
base=pd.DataFrame(dict(fold=fold,seller=t.seller,city=t.city,private=t.private,
                       old=t.reg_year<=2011,miss=t.km.isna(),y=y,e=y-pred,loss=abs(y-pred),sign=np.sign(y-pred),
                       zero=y==0,low=y<=.3,high=y>=15,pred=pred,firm=t.price_firm,photos=t.n_photos,
                       description=t.logical,fields=t.fields,month=t.post_month,**aux))
base['block']=pd.factorize(pd.MultiIndex.from_arrays([t.city,np.floor(t.lat/.04),np.floor(t.lon/.04)]))[0]
base['a']=np.digitize(base.A,[-.12,.12])
base['d']=np.digitize(base.D,[-.12,.12])
base['b']=np.digitize(base.B,[.05])
base['score']=np.digitize(pred,[.3,5,10])
base['positive']=y.where(y>0)
base['selection']=(y>0).astype(float)
base['km_known']=~base.miss
markets=pd.DataFrame(rows).set_index('i').join(base)
sig=pd.DataFrame(signal).set_index('i').join(base)
assert len(sig)==3794 and sig.index.is_unique
markets['countbin']=np.digitize(markets.n,[1,3,5,10,20,40])
markets['outside_bin']=np.digitize(markets.rank_out,[.25,.5,.75])
markets['supported']=(markets.n>=5)&(markets.sellers>=2)
assert markets.query("scope=='P76'").supported.sum()==267
def overview(k,h):
    s=h[h.supported]
    return dict(scope=k,total=len(h),none=h.n.eq(0).sum(),n1=h.n.ge(1).sum(),n3=h.n.ge(3).sum(),n5=h.n.ge(5).sum(),
                eligible=len(s),n10=h.n.ge(10).sum(),median_all=h.n.median(),median_eligible=s.n.median(),mean_other=s.prop_other_model.mean(),
                few=(s.cheaper==0).sum(),onecheap=(s.cheaper>=1).sum(),cheap10=s.cheap10.mean(),iqr=s.iqr.median(),
                all_distinct=s.hhi.sub(1/s.n).abs().lt(1e-10).sum(),HHI_med=s.hhi.median(),HHI_high=(s.hhi>=.5).sum(),
                rho_hhi_n=s.hhi.corr(s.n,method='spearman'),ratio_sellers=(s.sellers/s.n).median(),outside10=(s.nout>=10).sum())
save(pd.DataFrame([overview(k,h) for k,h in markets.groupby('scope')]),'couverture')
# Associations conditionnelles. Aucune référence calculée sur les lignes de validation.
# Les rangs de diagnostic sont centrés dans des cellules définies a priori.
# Ils ne servent pas de prédicteurs. Intervalles de sensibilité par blocs.
def rho(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    den=np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/den) if den>1e-12 else np.nan
def interval(h,key):
    labels,codes=np.unique(h[key].to_numpy(),return_inverse=True)
    if len(labels)<15:return np.nan,np.nan
    rng=np.random.default_rng(761208)
    x=h.x.to_numpy();v=h.v.to_numpy()
    sums=np.array([np.bincount(codes,weights=arr) for arr in (x*v,x*x,v*v)])
    vals=[]
    for _ in range(20):
        q=rng.integers(len(labels),size=(100,len(labels)))
        xy,xx,yy=sums[:,q].sum(axis=2)
        good=(xx*yy)>1e-14
        vals.extend(xy[good]/np.sqrt(xx[good]*yy[good]))
    return np.quantile(vals,[.025,.975]) if len(vals)>50 else (np.nan,np.nan)
def assoc(h,var,target,cols,boot=False):
    g=h.loc[h[var].notna()&h[target].notna()].copy()
    ans=dict(n=len(g),raw=g[var].corr(g[target],method='spearman') if g[var].nunique()>1 and g[target].nunique()>1 else np.nan)
    group=g.groupby(cols,observed=True)
    length=group[var].transform('size')
    ok=length.ge(10)&(group[var].transform('max')-group[var].transform('min')).gt(1e-10)
    for c,key in [(var,'x'),(target,'v')]:
        g[key]=group[c].rank()/(length+1)-.5
    u=g.loc[ok]
    ans.update(used=len(u),conditional=rho(u.x,u.v))
    for j in range(1,6):
        q=u.loc[u.fold.eq(j)]
        ans['n'+str(j)]=len(q)
        ans['fold'+str(j)]=rho(q.x,q.v) if len(q)>=25 else np.nan
    if boot and len(u)>50:
        for c in ['seller','block']:
            ans[c+'_lo'],ans[c+'_hi']=interval(u,c)
    return ans

core=['fold','private','old','miss','a','d']
# Maintenir le support quand les segments sont petits.
lite=['fold','private','old','a']
results=[]
for scope,h in markets.groupby('scope'):
    for k in ['n','rare','cheaper','cheaper_sellers','cheap_share','rank_local','cheap10','rank_out','rank_diff','excess','rel','iqr','hhi','repeat','eff']:
        g=h if k in ['n','rare'] else h.loc[h.supported]
        if k in ['rank_diff','rank_out','excess','rank_local']: g=g[g.nout>=10]
        for target in ['y','e','sign','loss']:
            ctrl=core if scope not in ['modele','P76','strict','fonction_mois'] else lite
            if k in ['repeat','hhi','eff','cheaper','cheaper_sellers']:ctrl=ctrl+['countbin']
            results.append(dict(scope=scope,var=k,outcome=target,adjustment='+'.join(ctrl),
                **assoc(g,k,target,ctrl,scope=='fonction' and target in ['e','sign'])))
save(pd.DataFrame(results),'associations')
sensitivity=[]
for scope in ['fonction','fonction_km','fonction_autre','fonction_mois','modele','P76']:
    h=markets[markets.scope.eq(scope)]
    for k in ['rank_local','rank_diff','cheap10','iqr','rare','repeat','hhi','n','cheaper_sellers']:
        g=h if k in ['rare','n'] else h[h.supported&(h.nout>=10)]
        for cols in [lite+['outside_bin'],lite+['city'],lite+['score'],core+['b'],['fold','private','n']]:
            if k in ['n','rare'] and ('outside_bin' in cols or 'n' in cols):continue
            sensitivity.append(dict(scope=scope,var=k,controls='+'.join(cols),**assoc(g,k,'sign',cols)))
save(pd.DataFrame(sensitivity),'sensibilite')
def outcomes(h):
    return dict(n=len(h),mae=h.loss.mean(),observed=h.y.median(),forecast=h.pred.median(),med=h.e.median(),
                under=(h.e>0).mean(),over=(h.e<0).mean(),sign=h.sign.mean(),zero=h.zero.mean(),low=h.low.mean(),
                positive=h.positive.median(),large=h.high.mean(),missing=h.miss.mean())
profiles=[]
for scope,h in markets.groupby('scope'):
    for k,cat in [('n',pd.cut(h.n,[-1,0,2,4,9,19,10000])),
                  ('rank',pd.cut(h.rank_local.where(h.supported),[-1,.25,.75,1])),
                  ('diff',pd.cut(h.rank_diff.where(h.supported&(h.nout>=10)),[-2,-.1,.1,2])),
                  ('repeated',h.repeat.gt(1e-10).where(h.supported))]:
        for level,v in h.groupby(cat,observed=True):
            profiles.append(dict(scope=scope,var=k,band=str(level),**outcomes(v)))
save(pd.DataFrame(profiles),'profils')
sigres=[];sigprofiles=[]
for level in ['global','local']:
    for key in ['n_photos','logical','title_length','fields','km_present','maint_present','version_present']:
        k=key+'_'+level
        for target in ['y','zero','e','sign','loss']:
            cols=core if key not in ['fields','km_present'] else [c for c in core if c!='miss']
            sigres.append(dict(ref=level,var=key,outcome=target,**assoc(sig,k,target,cols,target=='sign')))
        for band,h in sig.groupby(np.sign(sig[k]),observed=True):
            sigprofiles.append(dict(ref=level,var=key,band=int(band),**outcomes(h)))
for k in ['photos','description','fields']:
    for target in ['y','zero','e','sign','loss']:
        cols=core if k!='fields' else [c for c in core if c!='miss']
        sigres.append(dict(ref='brut',var=k,outcome=target,**assoc(sig,k,target,cols)))
save(pd.DataFrame(sigres),'information')
save(pd.DataFrame(sigprofiles),'info_profils')
selection=[]
for k,h in base.groupby(['private','firm','miss']):
    selection.append(dict(private=k[0],firm=k[1],km_missing=k[2],**outcomes(h)))
save(pd.DataFrame(selection),'selection')
assert y.notna().all()
(out/'controle.json').write_text(json.dumps(dict(train=len(t),negotiable=len(sig),mae=abs(y-pred).mean(),
     positives=int((y>0).sum()),zero=int((y==0).sum()),atom=int((y==.3).sum()),months=t.post_month.value_counts().sort_index().to_dict(),
     refs_info={c:int((sig['n_'+c]>=10).sum()) for c in ['local','global']},
     signatures={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [path,r/'campagne_p36/oof_aligned.npz',r/'campagne_p45/oof_aligned.npz']}),
     indent=2),encoding='utf8')
# Sensibilités H2 et H3 sur populations identiques.
placebo=[]
w=markets.query("scope=='fonction'").loc[list(placebos)].copy()
for j in [-1,*range(49)]:
    w['check']=w.rank_local if j==-1 else [placebos[i][j] for i in w.index]
    placebo.append(dict(draw=j,**assoc(w,'check','sign',core)))
save(pd.DataFrame(placebo),'hors_ville')
dominance=[]
for label in ['fonction','fonction_km','modele','strict','fonction_mois']:
    g=markets[markets.scope.eq(label)&markets.supported&markets.eligible_here.ge(5)&markets.eligible_else.ge(10)].copy()
    g['domgap']=g.domshare_here-g.domshare_else
    for key in ['domshare_here','domshare_else','domgap']:
        dominance.append(dict(scope=label,feature=key,any_count=int(g.dominant_here.gt(0).sum()),
                         **assoc(g,key,'sign',core,label=='fonction')))
save(pd.DataFrame(dominance),'dominance')
matched=[]
for location in ['global','local']:
    for raw,var in [('photos','n_photos'),('description','logical'),('fields','fields')]:
        k=var+'_'+location
        h=sig[sig[k].notna()].copy()
        controls=core if raw!='fields' else [c for c in core if c!='miss']
        h['level']=np.floor(h[raw]) if raw!='description' else np.floor(2*h.description)
        for kind,field,cells in [('brut',raw,controls),('ecart',k,controls),('niveau_fixe',k,controls+['level'])]:
            matched.append(dict(zone=location,var=raw,method=kind,**assoc(h,field,'sign',cells)))
save(pd.DataFrame(matched),'info_comparee')
# Analyse exploratoire supplémentaire motivée par les signes de fonction_km.
km_pool=markets.query("scope=='fonction_km' and supported and nout>=10").copy()
plain=markets[markets.scope.eq('fonction')].loc[km_pool.index].copy()
checks=[]
for name,g in [('avec_km',km_pool),('sans_filtre_km',plain)]:
    for key in ['rank_diff','excess','rank_local','rank_out']:
        for label,subset in [('ensemble',g),('hors_pli3',g[g.fold!=3]),*[(f'sans_ville_{city}',g[g.city!=city]) for city in sorted(g.city.unique())]]:
            checks.append(dict(variant=name,feature=key,sample=label,**assoc(subset,key,'sign',core,label=='ensemble')))
save(pd.DataFrame(checks),'controle_km')
def envelope(g):
    # Gain maximal de décalages par tranche, sans bornage, calculé par statistiques d'ordre.
    x=np.sort(g.e.to_numpy());j=len(x)//2
    return (abs(x).sum()-(x[len(x)-j:].sum()-x[:j].sum()))/len(t)
bounds=[]
for name,h in [('km',km_pool),('tous',markets.query("scope=='fonction' and supported and nout>=10"))]:
    for k in ['rank_diff','excess','rank_local']:
        thresholds=[-2,-.1,.1,2] if k!='rank_local' else [-2,.25,.75,2]
        for cat,g in h.groupby(pd.cut(h[k],thresholds),observed=True):
            bounds.append(dict(scope=name,feature=k,band=str(cat),gain_max=envelope(g),**outcomes(g)))
save(pd.DataFrame(bounds),'bornes')
