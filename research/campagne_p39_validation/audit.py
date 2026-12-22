"""P39 : diagnostics descriptifs, lecture d'archives. Ne lance aucun estimateur."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import KFold, GroupKFold

D=Path(__file__).resolve().parent
R=D.parents[1]
o={'versions':[np.__version__,pd.__version__,sklearn.__version__],'sha256':{}}
def src(name):
    p=R/name
    o['sha256'][name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def npz(name):
    with np.load(src('research/'+name+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}
def info(name):
    return json.loads(src('research/'+name+'.json').read_text(encoding='utf8'))

t,u=[pd.read_csv(src('data/'+s+'.csv'),usecols=lambda c:c!='n_messages') for s in ['train','test']]
assert o['sha256']['data/train.csv']=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
assert t.id.is_unique and u.id.is_unique and not t.id.isin(u.id).any()
assert set(t)==set(u)|{'discount'} and (len(t),len(u))==(5000,3000)
n=len(t)
x=pd.concat([t[u.columns],u],ignore_index=True).drop(columns='id')
o['doublons']=[int(x.iloc[:n].duplicated().sum()),int(x.iloc[n:].duplicated().sum()),
               len(x.iloc[:n].merge(x.iloc[n:],on=list(x),how='inner'))]
raw=list(x)
x['petit_prix']=x.price_mad.lt(1000)
x['grand_moteur']=x.engine_l.gt(10)
x['prix']=x.price_mad.where(~x.petit_prix,x.price_mad*1000)
x['litres']=x.engine_l.where(~x.grand_moteur,x.engine_l/1000)
x['ancien']=x.reg_year.le(2011)
x['sans']=x.km.isna()
x['ferme']=x.price_firm.eq(1)
x['pro']=x.seller_type.eq('dealer')
x['options']=x.filter(regex='^opt_').sum(axis=1)
x['ancien_sans_neg']=x.ancien & x.sans & ~x.ferme
x['tranche_prix']=pd.cut(x.prix,[0,50000,100000,200000,400000,np.inf])
x['periode']=pd.cut(x.reg_year,[0,2007,2011,2014,2018,np.inf])
x['mot']=pd.cut(x.litres,[0,1.4,1.8,2.5,np.inf])
x['tranche_km']=pd.cut(x.km,[-1,0,50000,100000,150000,np.inf])
x['photos']=pd.cut(x.n_photos,[-1,2,5,10])
def key(cols):
    return x[cols.split()].astype('string').fillna('NA').agg('|'.join,axis=1)
comb={'mm':'make model','mma':'make model reg_year','tech':'fuel gearbox mot',
      'mix16':'pro ferme ancien sans','mix32':'pro ferme periode sans',
      'age_prix':'periode tranche_prix','age_km':'periode tranche_km',
      'type_ville':'pro city','commerce':'pro ferme photos service_history',
      'manquants':'km version service_history body_type color seats doors fuel gearbox',
      'mmakp':'make model reg_year km prix'}
for name,cols in comb.items():
    x[name]=key(cols) if name!='manquants' else x[cols.split()].isna().astype(int).astype(str).agg(''.join,axis=1)
a=x.iloc[:n]; b=x.iloc[n:]
o['variables']={}
for c in raw+['prix','litres','options','ancien','sans','ancien_sans_neg','petit_prix','grand_moteur','ferme','pro']:
    l,r=a[c],b[c]
    h=dict(na=[int(l.isna().sum()),int(r.isna().sum())],distinct=[l.nunique(),r.nunique()],
           absent_train=int((r.notna()&~r.isin(l)).sum()))
    if pd.api.types.is_numeric_dtype(l):
        h.update(moy=[l.mean(),r.mean()],smd=(r.mean()-l.mean())/np.sqrt((l.var()+r.var())/2),
                 q=[v.astype(float).quantile([0,.1,.25,.5,.75,.9,1]).tolist() for v in (l,r)])
    o['variables'][c]=h

def tvstat(s,m):
    # Référence descriptive : redistributions aléatoires des seules covariables.
    codes,levels=pd.factorize(s.astype('string').fillna('NA'))
    tot=np.bincount(codes)
    def tv(count):
        return abs(count/m-(tot-count)/(len(codes)-m)).sum()/2
    first=np.bincount(codes[:m],minlength=len(tot))
    delta=(tot-first)/(len(codes)-m)-first/m
    rng=np.random.default_rng(390039)
    vals=[tv(np.bincount(codes[rng.choice(len(codes),m,replace=False)],minlength=len(tot))) for _ in range(499)]
    top=np.argsort(-abs(delta))[:4]
    return dict(tv=tv(first),aleatoire_med=np.median(vals),aleatoire_q95=np.quantile(vals,.95),
                grands_ecarts={str(levels[i]):[int(first[i]),int(tot[i]-first[i]),delta[i]] for i in top})
o['tv']={k:tvstat(x[k],n) for k in ['make','reg_year','city','fuel','gearbox','body_type',
    'service_history','origin','seller_type','price_firm','tranche_prix','post_month','mot','options',*comb]}
o['tv']['vendeur_pro']=tvstat(x.seller_id[x.pro],int(a.pro.sum()))
o['profils']={}
for tag,d in [('train',a),('test',b)]:
    h=d[d.pro]
    o['profils'][tag]=dict(pro=len(h),vendeurs_pro=h.seller_id.nunique(),max_pro=int(h.seller_id.value_counts().max()),
        prive_unique=d.loc[~d.pro,'seller_id'].is_unique,km0=int(d.km.eq(0).sum()),
        vendeurs_cc=d.loc[d.grand_moteur,'seller_id'].nunique(),
        vendeurs_formats_mixtes=int((d.groupby('seller_id').grand_moteur.nunique()>1).sum()),
        support_prix=[d.loc[d.petit_prix,'price_mad'].max(),d.loc[~d.petit_prix,'price_mad'].min()],
        support_moteur=[d.loc[~d.grand_moteur,'engine_l'].max(),d.loc[d.grand_moteur,'engine_l'].min()],
        par_type={k:dict(n=len(g),ferme=g.ferme.mean(),ancien=g.ancien.mean(),sans=g.sans.mean(),
                         prix=g.prix.median(),photos=g.n_photos.mean()) for k,g in d.groupby('seller_type')})
o['formats_mixtes_communs']=int((x.groupby('seller_id').grand_moteur.nunique()>1).sum())
o['marques']={str(k):[int(a.make.eq(k).sum()),int(b.make.eq(k).sum())] for k in sorted(x.make.unique())}
o['annees']={str(k):[int(a.reg_year.eq(k).sum()),int(b.reg_year.eq(k).sum())] for k in sorted(x.reg_year.unique())}

def hybrid():
    # Transcription de campagne_01/validation.py, contrôlée contre les indices archivés.
    rng=np.random.default_rng(613)
    f=np.full(n,-1)
    sizes=np.zeros(5,int)
    for idx in t.groupby('seller_id',sort=True).indices.values():
        if len(idx)<2: continue
        order=np.argsort(sizes+rng.random(5))
        assign=np.resize(order,len(idx))
        f[rng.permutation(idx)]=assign
        sizes+=np.bincount(assign,minlength=5)
    for typ in ('dealer','private'):
        ix=np.flatnonzero((f<0)&t.seller_type.eq(typ).to_numpy())
        f[rng.permutation(ix)]=np.resize(np.argsort(sizes),len(ix))
        sizes+=np.bincount(f[ix],minlength=5)
    assert min(f)>=0
    return f+1
def labels(splits):
    f=np.zeros(n,int)
    for j,(_,v) in enumerate(splits,1): f[v]=j
    assert np.bincount(f)[1:].tolist()==[1000]*5
    return f
folds={str(s):labels(KFold(5,shuffle=True,random_state=s).split(t)) for s in (42,2025,220319)}
folds['seller']=labels(GroupKFold(5).split(t,groups=t.seller_id))
folds['hybride']=hybrid()
def support(ref,q):
    result={}
    for key in ('seller_id','make','mm','mma','version','mmakp'):
        result[key]=q[key].map(ref[key].value_counts()).fillna(0).astype(int)
    return pd.DataFrame(result)
def summary(c):
    q=x.loc[c.index]
    return dict(n=len(q),pro=q.pro.mean(),connu=c.seller_id.gt(0).mean(),
                pro_connu=c.seller_id[q.pro].gt(0).mean(),prive_connu=c.seller_id[~q.pro].gt(0).mean(),
                pro_10=c.seller_id[q.pro].ge(10).mean(),pro_med=c.seller_id[q.pro].median(),
                mm=c.mm.gt(0).mean(),mm5=c.mm.ge(5).mean(),mma=c.mma.gt(0).mean(),mma5=c.mma.ge(5).mean(),
                version=c.version[q.version.notna()].gt(0).mean(),mmakp=c.mmakp.gt(0).mean(),
                ancien=q.ancien.mean(),sans=q.sans.mean(),ferme=q.ferme.mean(),
                ancien_sans_neg=q.ancien_sans_neg.mean(),prix=q.prix.median())
def var_dist(q,ref,k):
    return q[k].value_counts(normalize=True).sub(ref[k].value_counts(normalize=True),fill_value=0).abs().sum()/2
o['test']=summary(support(a,b))
o['protocoles']={}
y=t.discount.to_numpy()
F=folds['220319']
for name,f in folds.items():
    parts=[]; matched=[]; old=np.full(n,np.nan); per=[]
    for j in range(1,6):
        ref,q=a[f!=j],a[f==j]
        c=support(ref,q); parts.append(c)
        matched.append(summary(support(ref,b)))
        h=summary(c)
        h.update(tv_mix16=var_dist(q,b,'mix16'),tv_annee=var_dist(q,b,'reg_year'),
                 tv_marque=var_dist(q,b,'make'),prix_abs=q.petit_prix.mean(),moteur_cc=q.grand_moteur.mean())
        if name!='220319':
            z=npz(f'campagne_01/decote_{name}_{j}')
            assert np.array_equal(z['idx'],q.index)
            old[z['idx']]=z['decote_net']
            h['mae_P2']=abs(y[f==j]-old[f==j]).mean()
        per.append(h)
    counts=pd.concat(parts).sort_index()
    assert np.array_equal(counts.index,np.arange(n))
    out=dict(global_oof=summary(counts),test_4000=pd.DataFrame(matched).mean().to_dict(),
             plis=per,dispersion=pd.DataFrame(per).std().to_dict())
    if name=='220319': dev_counts=counts
    else:
        assert np.isfinite(old).all()
        out['P2']={k:abs(y-old)[m].mean() for k,m in dict(tous=np.ones(n,bool),pro=a.pro,prive=~a.pro).items()}
    o['protocoles'][name]=out
def save():
    (D/'diagnostic.json').write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda s:s.item())+'\n',encoding='utf8')
# Archives communes et contrôles d'alignement
records={}
for name in ['31','36','37_simplicite','38','25','25bis']:
    z=npz('campagne_p'+name+'/oof_aligned')
    assert np.array_equal(z['idx'],np.arange(n)) and np.array_equal(z['fold'],F)
    if 'id' in z: assert np.array_equal(z['id'],t.id)
    if 'y' in z: assert np.allclose(z['y'],y,atol=1e-12,rtol=0)
    records[name]=z
p31=records['31']; p37=records['37_simplicite']; p38=records['38']
s9=p31['s9']; s8=records['25']['s8']; p22=np.empty(n)
assert np.array_equal(s9,p38['S9']) and np.array_equal(s9,p37['S9'])
assert np.array_equal(s9,records['36']['s9']) and np.allclose(s8,records['25bis']['s8'])
o['selection']=[]
for j in range(1,6):
    idx=np.flatnonzero(F==j)
    z=npz(f'campagne_p22/fold_{j}')
    assert np.array_equal(idx,z['idx']) and np.allclose(s8[idx],z['s8'],rtol=0,atol=1e-12)
    p22[idx]=z['shared']
    sel={}
    for name in ('37_simplicite','38'):
        z=npz(f'campagne_p{name}/fold_{j}')
        assert np.array_equal(idx,z['idx'])
        for k,h in z.items():
            if k!='idx': assert np.array_equal(h,records[name][k][idx])
        sel[name]=info(f'campagne_p{name}/fold_{j}_info')['selected']
    o['selection'].append(sel)
assert max(abs(s9-.75*s8-.25*p22))<1e-10
pred=dict(S9=s9,S8=s8,P22=p22,P26=p31['p26_adaptive'],P31=p31['s9_75_mass_25'],
          P25=records['25']['blend'],P25bis=records['25bis']['selected'],P36=records['36']['full'],
          A=p37['A'],B=p37['B'],C=p37['C'])
pred.update({k:v for k,v in p38.items() if k.startswith(('hgb_','lgb_','cat_'))})
assert all(np.isfinite(h).all() and min(h)>=0 and max(h)<=100 for h in pred.values())
loss=pd.DataFrame({k:abs(y-v) for k,v in pred.items()})
o['mae']=loss.mean().to_dict()
o['par_pli']=loss.groupby(F).mean().to_dict('index')
o['gains']={}
for first,second in [('S8','S9'),('S8','P26'),('S9','P31'),('S9','P26'),('S9','C'),
                     ('S9','cat_full_1'),('cat_full_1','C'),('A','B'),('B','C'),
                     ('cat_full_0','cat_full_1'),('cat_base_1','cat_full_1')]:
    g=loss[first]-loss[second]
    def se(group):
        block=(g-g.mean()).groupby(group).sum()
        return np.linalg.norm(block)/n*np.sqrt(len(block)/(len(block)-1))
    def remove(group):
        h=g.groupby(group).agg(['size','sum'])
        val=(g.sum()-h['sum'])/(n-h['size'])
        return [val.min(),val.max()]
    o['gains'][first+'->'+second]=dict(gain=g.mean(),plis=g.groupby(F).mean().tolist(),
        se_ligne=g.std()/np.sqrt(n),se_vendeur=se(a.seller_id),se_mm=se(a.mm),se_pli=se(F),
        sans_pli=remove(F),sans_vendeur=remove(a.seller_id),sans_modele=remove(a.mm),
        neg=g[~a.ferme].mean(),ferme=g[a.ferme].mean(),pro=g[a.pro].mean(),prive=g[~a.pro].mean())

# Post-stratification des pertes figées. Pas de prédictions sur le test.
test_counts=support(a,b)
partitions={k:x[k] for k in ['mix16','mix32','origin','age_km','age_prix','type_ville','commerce',
                              'periode','seller_type','ancien','ferme','sans','tranche_prix']}
partitions['origine_age_type']=key('origin periode pro')
for k in ('mm','mma','seller_id'):
    partitions['support_'+k]=pd.cut(pd.concat([dev_counts[k],test_counts[k]]),[-1,0,4,9,19,49,np.inf])
partitions['support_mma_mix']=partitions['support_mma'].astype(str)+'|'+x.pro.astype(str)+'|'+x.ferme.astype(str)
partitions['mix16_origine']=x.mix16+'|'+x.origin
o['standardisation']={}
for k,total in partitions.items():
    part=total.astype(str)
    it,iv=part.iloc[:n],part.iloc[n:]
    ct=it.value_counts()
    freq=iv.value_counts(normalize=True)
    missing=freq[~freq.index.isin(ct.index)].sum()
    if missing>0:
        o['standardisation'][k]=dict(non_couvert=missing)
        continue
    w=it.map(freq.reindex(ct.index,fill_value=0)*n/ct)
    assert abs(w.sum()-n)<1e-7
    out=dict(min_train=ct.min(),max_poids=w.max(),effectif=n**2/sum(w*w),
             valeur=loss.mul(w,axis=0).mean().to_dict())
    if k in ['mix16','origin','support_mma','support_mm','support_seller_id']:
        tab=loss.groupby(it).mean()[['S9','S8','C','cat_full_1','P31']]
        tab['train']=ct; tab['test']=iv.value_counts().reindex(ct.index,fill_value=0)
        tab['effet_S9']=(tab.test/len(b)-tab.train/n)*tab.S9
        out['detail']=tab.to_dict('index')
    o['standardisation'][k]=out
o['std_plis']=[]
for j in range(1,6):
    tab=loss[F==j].groupby(a.mix16[F==j]).mean()
    target=b.mix16.value_counts(normalize=True)
    assert set(target.index)<=set(tab.index)
    o['std_plis'].append(tab.mul(target,axis=0).sum().to_dict())
# Déplacement de composition de l'origine au sein de strates de covariables
o['origine_conditionnelle']={}
for k in ['periode','mix16','make','age_prix']:
    train_mix=a.groupby(k,observed=True).origin.agg(lambda v:v.eq('WW au Maroc').mean())
    expected=b[k].map(train_mix).astype(float)
    o['origine_conditionnelle'][k]=dict(couvert=expected.notna().mean(),attendu=expected.mean(),
        observe=b.loc[expected.notna(),'origin'].eq('WW au Maroc').mean())
# Soutien des agrégats P37/P38. Z est calculé sans y.
def price_table(ref,q):
    yr=ref.reg_year.clip(lower=2002)
    lp=np.log(ref.prix)
    med=lp.groupby(yr).median()
    rel=lp-yr.map(med)
    by=rel.groupby(ref.mm).agg(['size','median'])
    selected=q.mm.map(by['size']).fillna(0)>=5
    v=np.log(q.prix)-q.reg_year.clip(lower=2002).map(med).fillna(lp.median())
    return pd.DataFrame(dict(z=v-q.mm.map(by['median']).where(selected,0.),selected=selected),index=q.index)
o['appui_Z']=[]
for j in range(1,6):
    train=a[F!=j]
    inner=pd.concat([price_table(a[(F!=j)&(F!=k)],a[F==k]) for k in range(1,6) if k!=j]).sort_index()
    outer=price_table(train,a[F==j])
    val=price_table(train,b)
    z=price_table(a,b)
    o['appui_Z'].append(dict(entrainement=inner.selected.mean(),validation=outer.selected.mean(),
         test4000=val.selected.mean(),test5000=z.selected.mean(),changement=(val.selected!=z.selected).mean(),
         ecart_abs_moyen=abs(val.z-z.z).mean(),ecart_abs_q90=abs(val.z-z.z).quantile(.9)))
# Même recette S8 sur deux partitions. Aucun mélange de prédictions entre partitions.
old8=npz('campagne_p21/p21a_fixed_oof')
f21=labels(KFold(5,shuffle=True,random_state=170319).split(t))
assert np.array_equal(old8['idx'],np.arange(n)) and np.array_equal(old8['fold'],f21)
assert max(abs(old8['A_D_50_50']-(old8['P20A']+old8['P20D'])/2))<1e-10
h=old8['A_D_50_50']
o['S8_deux_partitions']=dict(mae170319=abs(h-y).mean(),mae220319=abs(s8-y).mean(),
     ecart_prediction_neg=abs(h-s8)[~a.ferme].mean(),ecart_score=abs(h-y).mean()-abs(s8-y).mean(),
     ecart_prediction_neg_q90=np.quantile(abs(h-s8)[~a.ferme],.9),
     moins_bon_170319=(abs(h-y)>abs(s8-y))[~a.ferme].mean(),P12_170319=abs(old8['P12']-y).mean())
p26=npz('campagne_p26/oof_aligned')
assert np.array_equal(p26['fold'],F) and np.array_equal(p26['idx'],np.arange(n))
assert max(abs(p26['s8_p22_p25bis']-pred['P26']))<1e-10
assert max(abs(.5*s8+.25*p22+.25*pred['P25bis']-pred['P26']))<1e-10
manifest=info('submission9/manifest')
o['recette']=dict(alpha_final=manifest['p25bis_alpha'],parite_finale=manifest['s8_full_parity_max'],
     alpha_developpement=[r['chosen_alpha'] for r in info('campagne_p25bis/run_info')['records']],
     convention_finale=manifest['full_fit_fold_convention'])
o['comparaisons']={}
for k in ['S8','P31','C','cat_full_1']:
    diffs=[v['valeur'][k]-v['valeur']['S9'] for v in o['standardisation'].values() if 'valeur' in v]
    o['comparaisons'][k]=dict(scenarios=len(diffs),min=min(diffs),max=max(diffs))
o['par_pli_Z']={k:[(loss[k+'_0']-loss[k+'_1'])[F==j].mean() for j in range(1,6)]
     for k in ['hgb_base','lgb_base','cat_base','hgb_full','lgb_full','cat_full']}
o['P38_categories']={}
for col in ['model','version','seller_id']:
    decoded=x[col].astype('string').str.strip().str.replace(r'\s+',' ',regex=True)
    seen=np.zeros(n,bool); retained=seen.copy(); sizes=[]
    for j in range(1,6):
        tab=decoded.iloc[:n][(F!=j)&~a.ferme].value_counts()
        names=sorted([k for k in tab.index if tab[k]>=2],key=lambda k:(-tab[k],k))[:200]
        ix=np.flatnonzero(F==j)
        seen[ix]=decoded.iloc[ix].isin(tab.index)
        retained[ix]=decoded.iloc[ix].isin(names)
        sizes.append(len(names))
    eligible=(~a.ferme)&a[col].notna()
    o['P38_categories'][col]=dict(n=int(eligible.sum()),distincts=sizes,
                vus=seen[eligible].mean(),retenus=retained[eligible].mean())
o['budget_statistique']=dict(contrastes_P38=len(info('campagne_p38/results')['contrasts']),
                            tirages=5000)
o['Z_moyenne']=pd.DataFrame(o['appui_Z']).mean().to_dict()
o['seuil_03']={}
for j in ['S8->S9','S9->P31','S9->C','S9->cat_full_1']:
    item=o['gains'][j]
    o['seuil_03'][j]={k:[item['gain']-1.96*item[k],item['gain']+1.96*item[k]] for k in ['se_vendeur','se_mm']}
# Contrôle du coût de la règle zéro et des segments qui déplacent les écarts.
o['segments']={}
for k,m in {'ferme':a.ferme,'neg':~a.ferme,'ancien_sans_neg':a.ancien_sans_neg,
            'neg_km':(~a.ferme)&(~a.sans),'neg_sans':(~a.ferme)&a.sans,
            'pro_neg':a.pro&~a.ferme,'prive_neg':~a.pro&~a.ferme,
            'formats_cc':a.grand_moteur,'format_prix':a.petit_prix}.items():
    o['segments'][k]=dict(n=int(m.sum()),mae=loss[m].mean().to_dict(),
        contributions_vs_S9=(loss[m].sub(loss.S9[m],axis=0).sum()/n).to_dict())
assert all((pred[k][a.ferme]==0).all() for k in ('C','cat_full_1','hgb_full_1','lgb_full_1'))
assert o['budget_statistique']['contrastes_P38']==36
for path in ['research/submission8/prepare.py','research/submission9/prepare.py','research/campagne_p22/run.py',
    'research/campagne_01/validation.py','research/campagne_01/decote.py','research/campagne_01/temoin.py',
    'kit/research_four_hypotheses.py','kit/research_missingness_local_20261213.py','kit/research_features.py',
    'research/campagne_p37_simplicite/run.py','research/campagne_p38/run.py','research/campagne_p38/analyze.py']:
    src(path)
assert o['sha256']['research/campagne_p22/run.py']==info('campagne_p22/run_info')['script_sha256']
save()
