"""P37. Description de deux CSV et de leurs prix, sans ajustement prédictif."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
BASE = D.parents[1] / 'data'
files = [BASE / (s+'.csv') for s in ('train', 'test')]
report = {'sha256': {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
          'versions': [pd.__version__, np.__version__]}
t, u = [pd.read_csv(p, usecols=lambda c: c != 'n_messages') for p in files]
assert len(t)==5000 and len(u)==3000 and set(t)==set(u)|{'discount'}
assert t.id.is_unique and u.id.is_unique and not t.id.isin(u.id).any()
assert u.id.equals(pd.read_csv(BASE/'sample_submission.csv').id)
assert t.discount.between(0,100).all()
cols = list(u.columns.drop('id'))
report['doublons'] = {'train': int(t.duplicated(cols).sum()), 'test': int(u.duplicated(cols).sum()),
                      'communs': len(t[cols].merge(u[cols], how='inner'))}

def clean(d):
    x = d.copy()
    x['price_mad'] = x.price_mad.where(x.price_mad >= 1000, x.price_mad*1000)
    x['engine_l'] = x.engine_l.where(x.engine_l <= 10, x.engine_l/1000)
    assert (x.price_mad>0).all() and (x.engine_l>0).all()
    for c in x.select_dtypes(include=['object','string']):
        x[c]=x[c].str.strip().str.replace(r'\s+', ' ', regex=True)
    return x

def describe(s):
    out = dict(absents=int(s.isna().sum()), distincts=s.nunique())
    if pd.api.types.is_numeric_dtype(s):
        out['min_q25_med_q75_max']=s.quantile([0,.25,.5,.75,1]).tolist()
    if s.nunique()<=30:
        out['effectifs']={str(k):int(v) for k,v in s.value_counts().items()}
    return out

def rho(a,b):
    xy=pd.concat([a,b],axis=1).dropna()
    if min(xy.nunique())<2:
        return None
    return float(xy.iloc[:,0].rank().corr(xy.iloc[:,1].rank()))

def groups(d, by):
    result={}
    for k,h in d.groupby(by,observed=True,dropna=False):
        key=' / '.join(map(str,k)) if isinstance(k, tuple) else str(k)
        y=h.discount
        result[key]=dict(n=len(y),med=y.median(),moy=y.mean(),zero=y.eq(0).mean(),
                         petit=y.le(.3).mean(),fort=y.ge(15).mean())
    return result

a,b=clean(t),clean(u)
g=a[a.price_firm.eq(0)].copy()
report['unites']={}
for name,d,x in [('train',t,a),('test',u,b)]:
    out={}
    for c,small in [('price_mad',d.price_mad<1000),('engine_l',d.engine_l<=10)]:
        out[c]=dict(max_bas=d.loc[small,c].max(), min_haut=d.loc[~small,c].min(),
                    modifies=int(d[c].ne(x[c]).sum()),apres=describe(x[c]))
    out['km_zero']=int(x.km.eq(0).sum())
    out['prix_grille_500']=int(x.price_mad.mod(500).eq(0).sum())
    out['modeles_multimarques']=x.groupby('model').make.nunique().loc[lambda s:s>1].index.tolist()
    out['annonces_par_type']=x.groupby('seller_type').seller_n_ads.agg(['min','median','max']).to_dict('index')
    out['vendeurs']=x.groupby('seller_type').seller_id.nunique().to_dict()
    report['unites'][name]=out

report['cible']=dict(**describe(t.discount),moy=t.discount.mean(),zero=int(t.discount.eq(0).sum()),
                     minimal=int(t.discount.eq(.3).sum()),autres=int(t.discount.gt(.3).sum()),
                     dixiemes=int(np.isclose(t.discount*10,np.round(t.discount*10)).sum()))
firm=a.price_firm.eq(1)
report['regle_fermes']=dict(n=int(firm.sum()),mae_zero=a.loc[firm,'discount'].mean(),
                           cout_global=a.loc[firm,'discount'].sum()/len(a),
                           requis_2_70=(2.70*len(a)-a.loc[firm,'discount'].sum())/len(g))
report['profils']={}
for c in u.columns:
    row=dict(train_brut=describe(t[c]),test_brut=describe(u[c]))
    if c!='id':
        row['inconnus_test_hors_na']=int((b[c].notna() & ~b[c].isin(a[c])).sum())
        if pd.api.types.is_numeric_dtype(g[c]):
            row['rho_neg']={typ:rho(h[c],h.discount) for typ,h in
                            [('tous',g),*list(g.groupby('seller_type'))]}
        if c=='price_firm':
            row['groupes']=groups(a,c)
        elif g[c].nunique()<=30:
            row['groupes']=groups(g,c)
        elif pd.api.types.is_numeric_dtype(g[c]):
            row['groupes']=groups(g,pd.qcut(g[c],5,duplicates='drop'))
        else:
            keep=g[c].value_counts().head(6).index
            row['groupes']=groups(g,g[c].where(g[c].isin(keep)|g[c].isna(),'autres'))
    report['profils'][c]=row

report['croisements']={
    'statut':groups(a,['price_firm','seller_type']),
    'entretien':groups(g,['seller_type','service_history']),
    'ville':groups(g,['seller_type','city']),
    'photos':groups(g,['seller_type',pd.cut(g.n_photos,[-1,2,5,10])]),
    'km':groups(g,np.select([g.km.isna(),g.km.eq(0)],['absent','zero'],default='positif')),
    'annee_km':groups(g,[g.reg_year.le(2011),g.km.isna()]),
    'options':groups(g,g.filter(regex='^opt_').sum(axis=1))}
report['redondance']=dict(engine_fiscal=rho(g.engine_l,g.fiscal_power),km_annee=rho(g.km,g.reg_year),
                         prix_annee=rho(g.price_mad,g.reg_year),volume_description=rho(g.seller_n_ads,g.desc_length),
                         options_cible=rho(g.filter(regex='^opt_').sum(axis=1),g.discount))
report['prix_par_annee']={str(k):dict(n=len(h),prix=h.price_mad.median(),rho=rho(h.price_mad,h.discount))
                            for k,h in g.groupby('reg_year')}

# Paires de négociables. Chaque paire non ordonnée figure une fois.
pairs={}
for label,keys in [('modele_annee',['make','model','reg_year']),
                   ('avec_type',['make','model','reg_year','seller_type']),
                   ('avec_type_km',['make','model','reg_year','seller_type',g.km.isna()])]:
    diffs=[]
    for _,h in g.groupby(keys):
        if len(h)<2:
            continue
        h=h.sort_values('price_mad')
        i,j=np.triu_indices(len(h),1)
        y=h.discount.to_numpy()
        p=h.price_mad.to_numpy()
        diffs.extend((y[j]-y[i])[p[j]>p[i]])
    diffs=np.asarray(diffs)
    pairs[label]=dict(paires=len(diffs),positif=(diffs>0).mean(),egal=(diffs==0).mean(),
                      negatif=(diffs<0).mean(),ecart_median=np.median(diffs))
report['paires']=pairs

# Statistiques des prix affichés. Aucun accès à une cible dans cette fonction.
# Les années jusqu'en 2002 forment une seule tranche pour éviter les très petits groupes.
def positions(ref,query):
    yr=ref.reg_year.clip(lower=2002)
    year_med=np.log(ref.price_mad).groupby(yr).median()
    rel=np.log(ref.price_mad)-yr.map(year_med)
    med=rel.groupby([ref.make,ref.model]).agg(['size','median'])
    m=med.reindex(pd.MultiIndex.from_frame(query[['make','model']]))
    z=np.log(query.price_mad)-query.reg_year.clip(lower=2002).map(year_med)
    assert z.notna().all()
    offset=np.where(m['size'].fillna(0)>=5,m['median'],0)
    return pd.DataFrame({'annee':z,'relatif':z-offset,
                         'appui':m['size'].fillna(0).to_numpy()},index=query.index)

# Uniquement le découpage de développement historique. Calculs descriptifs hors bloc.
fold=np.empty(len(a),int)
fold[np.random.RandomState(220319).permutation(len(a))]=np.repeat(np.arange(1,6),1000)
x=a[cols]
z=pd.concat([positions(x[fold!=j],x[fold==j]) for j in range(1,6)]).sort_index()
assert z.index.equals(a.index)
test_z=positions(x,b[cols])
assert test_z.index.equals(b.index)
# Vérification sur un exemple par pli, par calcul direct sans jointure.
for j in range(1,6):
    ref=x[fold!=j]
    year=ref.reg_year.clip(lower=2002)
    for i in [z.index[(fold==j)&(z.appui>=5)][0],z.index[(fold==j)&(z.appui<5)][0]]:
        row=x.loc[i]
        peers=ref[(ref.make==row.make)&(ref.model==row.model)]
        def deviation(item):
            return np.log(item.price_mad)-np.median(np.log(ref.loc[year.eq(max(item.reg_year,2002)),'price_mad']))
        adjustment=np.median([deviation(h) for h in peers.itertuples()]) if len(peers)>=5 else 0
        assert np.isclose(z.loc[i,'relatif'],deviation(row)-adjustment)
report['position']={}
for c,s in [('absolu',a.price_mad),('annee',z.annee),('relatif',z.relatif)]:
    report['position'][c]=dict(rho=rho(s.loc[g.index],g.discount),
        par_pli=[rho(s.loc[h.index],h.discount) for _,h in g.groupby(fold[g.index])],
        par_type={k:rho(s.loc[h.index],h.discount) for k,h in g.groupby('seller_type')},
        par_km={str(k):rho(s.loc[h.index],h.discount) for k,h in g.groupby(g.km.isna())},
        quintiles=groups(g,pd.qcut(s.loc[g.index],5,duplicates='drop')))
report['couverture']={}
for key in ['seller_id','model','version','make']:
    seen=pd.concat([x.loc[fold==j,key].isin(x.loc[fold!=j,key]) for j in range(1,6)]).sort_index()
    report['couverture'][key]=dict(oof=seen[x[key].notna()].mean(),
                                   test=b[key].dropna().isin(x[key]).mean())
report['couverture']['appui_5']=dict(oof=z.appui.ge(5).mean(),test=test_z.appui.ge(5).mean())
for typ in ['private','dealer']:
    h=b[b.seller_type.eq(typ)]
    report['couverture'][typ]=dict(n=len(h),test=h.seller_id.isin(x.seller_id).mean())
report['partitions']={str(j):dict(n=int((fold==j).sum()),neg=int((fold[g.index]==j).sum()))
                      for j in range(1,6)}
# Les seuils descriptifs ci-dessous ne servent jamais à encoder les futures lignes.
sub=g.assign(position=z.loc[g.index,'relatif'],sans=g.km.isna(),ancien=g.reg_year.le(2011))
report['position_strates']={}
for keys,h in sub.groupby(['seller_type','ancien','sans']):
    report['position_strates'][str(tuple(map(str,keys)))]=dict(
        n=len(h),rho=rho(h.position,h.discount),
        med_bas=h.loc[h.position<0,'discount'].median(),
        med_haut=h.loc[h.position>=0,'discount'].median())
report['position_controles']={}
for key,mask in {'appui':z.appui.ge(5),'repli':z.appui.lt(5),'prix_initial_grand':t.price_mad.ge(1000)}.items():
    h=sub.loc[mask.loc[sub.index]]
    report['position_controles'][key]=dict(n=len(h),rho=rho(h.position,h.discount))
report['unites']['train']['remise_format_prix']=groups(g,t.loc[g.index,'price_mad'].lt(1000))
report['position_test']={k:describe(v) for k,v in {'oof':z.relatif,'test':test_z.relatif}.items()}
report['positions_par_pli']={}
for j in range(1,6):
    h=sub.loc[fold[sub.index]==j]
    report['positions_par_pli'][str(j)]=groups(h,pd.qcut(h.position,5,duplicates='drop'))
(D/'diagnostic.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False,
    default=lambda v:v.item())+'\n',encoding='utf-8')
