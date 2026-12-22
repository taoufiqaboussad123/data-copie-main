"""P41 : statistiques hors pli et contrastes figés, aucun estimateur entraîné."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
R=D.parents[1]
out={'sha':{},'versions':[pd.__version__,np.__version__]}
def src(s):
    f=R/s
    out['sha'][s]=hashlib.sha256(f.read_bytes()).hexdigest()
    return f
def load(k):
    with np.load(src('research/'+k+'.npz'),allow_pickle=False) as z:
        return dict(z)
t,u=[pd.read_csv(src('data/'+k+'.csv'),usecols=lambda c:c!='n_messages') for k in ('train','test')]
assert out['sha']['data/train.csv']=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
def labels(seed):
    f=np.zeros(len(t),int)
    f[np.random.RandomState(seed).permutation(len(t))]=np.repeat(np.arange(1,6),1000)
    return f
F=labels(220319)
z=load('campagne_p31/oof_aligned')
assert np.array_equal(z['id'],t.id) and np.array_equal(F,z['fold'])
t['fold']=F
t['s9']=z['s9']
y=t.discount.to_numpy()
s=z['s9']
s8,p0,pm=np.zeros((3,len(t)))
for j in range(1,6):
    v=load(f'campagne_p22/fold_{j}')
    ix=v['idx']
    assert np.array_equal(ix,np.flatnonzero(F==j))
    assert np.max(abs(s[ix]-.75*v['s8']-.25*v['shared']))<1e-10
    s8[ix],p0[ix],pm[ix]=v['s8'],v['p0_shared'],v['pm_shared']
t['zero']=(y==0).astype(float)
t['mini']=(y==.3).astype(float)
t['low']=(y<=.3).astype(float)
t['high']=(y>=15).astype(float)
t['r']=y-s
t['sign']=np.sign(y-s)
t['e0']=t.zero-p0
t['elow']=t.low-p0-(1-p0)*pm
t['prix']=t.price_mad.where(t.price_mad>=1000,t.price_mad*1000)
t['engine']=t.engine_l.where(t.engine_l<=10,t.engine_l/1000)
t['early']=t.post_month<=4
pro=t.seller_type.eq('dealer')
flex=t.price_firm.eq(0)
testpro=u.seller_type.eq('dealer')
testflex=u.price_firm.eq(0)
E=abs(y-s)
out['loss']={}
for name,m in dict(all=pro|~pro,pro=pro,private=~pro,neg_pro=pro&flex,firm_pro=pro&~flex).items():
    out['loss'][name]=dict(n=m.sum(),mae=E[m].mean(),sum=E[m].sum(),part=E[m].sum()/E.sum(),
       global_cost=E[m].sum()/len(t),gain_for_local_250=(E.sum()-2.5*len(t))/m.sum(),
       s8_minus_s9=(abs(y-s8)-E)[m].mean(),folds=[E[m&(F==j)].mean() for j in range(1,6)])
out['support']={}
out['identite']={}
for k,h in [('train',t[pro]),('test',u[testpro])]:
    grp=h.groupby('seller_id')
    out['identite'][k]=dict(ids=grp.ngroups,max=grp.size().max(),variation={col:int((grp[col].nunique()>1).sum())
       for col in ['city','seller_n_ads','seller_since_months','phone_verified']},
       mois_multi=int((h.groupby(['seller_id','post_month']).size()>1).sum()),
       mois_tenure=int((h.groupby(['seller_id','post_month']).seller_since_months.nunique()>1).sum()))
def coverage(a,b):
    n=b.seller_id.map(a.seller_id.value_counts()).fillna(0)
    return dict(n=len(n),med=n.median(),**{'ge'+str(i):int((n>=i).sum()) for i in (1,5,10,20,25,50)})
for key,m,w in [('pro',pro,testpro),('neg',pro&flex,testpro&testflex),('ferme',pro&~flex,testpro&~testflex)]:
    out['support'][key]=dict(test=coverage(t[m],u[w]))
    for label,mref in [('tous',pro),('meme_statut',m)]:
        counts=np.zeros(len(t))
        for j in range(1,6):
            counts[F==j]=t.loc[F==j,'seller_id'].map(t.loc[(F!=j)&mref,'seller_id'].value_counts()).fillna(0)
        out['support'][key][label]={str(i):int((counts[m]>=i).sum()) for i in [1,5,10,20,25,50]}
out['support']['private_test']=int(u.loc[~testpro,'seller_id'].isin(t.seller_id).sum())
out['support']['hgb_test_neg']=coverage(t[pro],u[testpro&testflex])
out['support']['hgb_neg_eligible_test']=coverage(t[pro&flex],u[testpro&testflex])
out['support']['singleton_min']=min(int((t[F!=j].seller_id.value_counts()==1).sum()) for j in range(1,6))
# Historique brut sur les quatre autres blocs exclusivement. Une ligne par vendeur et bloc tenu à part.
metrics=['zero','mini','low','discount','high']
def aggregate(d):
    return d.groupby('seller_id').agg(n=('discount','size'),zero=('zero','mean'),mini=('mini','mean'),
         low=('low','mean'),discount=('discount','median'),high=('high','mean'))
def corr(a,b):
    if np.std(a)<1e-12 or np.std(b)<1e-12:return None
    return np.corrcoef(a,b)[0,1]
def tables(g,mode):
    parts=[]
    for j in range(1,6):
        h=g[g.fold!=j]; q=g[g.fold==j]
        if mode=='avant':
            h=h[h.early]; q=q[~q.early]
        assert set(h.index).isdisjoint(q.index)
        part=aggregate(q).join(aggregate(h).add_prefix('hist_'))
        part['fold']=j
        parts.append(part.reset_index())
    return pd.concat(parts,ignore_index=True)
out['hist']={}
all_tables=[]
for typ,m in [('tous',pro),('neg',pro&flex),('fermes',pro&~flex)]:
    for mode in ['normal','avant']:
        d=tables(t[m],mode)
        d['segment']=typ;d['periode']=mode
        all_tables.append(d)
        for limit in [1,5,10,20]:
            a=d[d.hist_n>=limit]
            if not len(a):continue
            stats={}
            for col in metrics:
                h=a['hist_'+col].to_numpy(); obs=a[col].to_numpy()
                q=np.quantile(h,[.1,.5,.9])
                stats[col]=dict(q=q.tolist(),corr=corr(h,obs),
                  moy_hist=h.mean(),moy_validation=obs.mean(),
                  par_pli=[corr(v['hist_'+col],v[col]) for _,v in a.groupby('fold') if len(v)>1])
            out['hist'][f'{typ}_{mode}_{limit}']=dict(blocs=len(a),ids=a.seller_id.nunique(),
                annonces=a.n.sum(),stats=stats)
pd.concat(all_tables,ignore_index=True).to_csv(D/'vendeurs_oof.csv',index=False,float_format='%.8g')
# Paires d'évaluation dans UN MÊME pli, donc le modèle de chacune ignore les deux réponses.
# Diagnostic de concordance, aucune prédiction de la seconde ligne par la première.
def paired(g,label):
    g=g.reset_index(drop=True)
    rows=[]
    for _,v in g.groupby(['fold','seller_id']):
        i,j=np.triu_indices(len(v),1)
        rows.extend(zip(v.index[i],v.index[j]))
    i,j=np.array(rows).T
    values=g[['zero','mini','low','discount','high','r','sign','e0','elow']].to_numpy()
    def stat(mat,idx):
        l,r=mat[i[idx]],mat[j[idx]]
        avg=(l.mean(0)+r.mean(0))/2
        var=((l*l).mean(0)+(r*r).mean(0))/2-avg**2
        return ((l*r).mean(0)-avg**2)/np.maximum(var,1e-12)
    early=g.early.to_numpy()
    biggest=g.seller_id.value_counts().index[0]
    masks={'tous':np.ones(len(i),bool),'mois_distincts':early[i]!=early[j],
           'sans_premier':g.seller_id.to_numpy()[i]!=biggest}
    for f in range(1,6):masks['pli'+str(f)]=g.fold.to_numpy()[i]==f
    result={}
    for k,m in masks.items():
        result[k]=dict(n=m.sum(),lignes=len(np.unique(np.r_[i[m],j[m]])),ids=g.seller_id.iloc[i[m]].nunique(),
                       obs=stat(values,m).tolist())
    # Permutation des vecteurs de résultats dans les mêmes cellules, sans passer d'un pli à l'autre.
    rng=np.random.default_rng(410041)
    for code,keys in [('vehicule',[g.fold,g.early,g.reg_year.le(2011),pd.cut(g.prix,[0,50000,150000,np.inf]),
                  g.km.isna(),g.engine.gt(1.8)]),
                 ('score',[g.fold,g.early,g.reg_year.le(2011),g.km.isna(),pd.cut(g.s9,[-1,.3,3,8,np.inf])])]:
        group=pd.factorize(pd.MultiIndex.from_arrays(keys))[0]
        order=np.argsort(group)
        active=['tous','mois_distincts','sans_premier']
        perms={k:[] for k in active}
        for _ in range(999):
            idx=np.empty(len(g),int)
            idx[order]=np.argsort(group+rng.random(len(g)))
            w=values[idx]
            for k in active:perms[k].append(stat(w,masks[k]))
        for k in active:
            result[k][code]=np.quantile(perms[k],[.025,.5,.975],axis=0).tolist()
        result['mobiles_'+code]=int((pd.Series(group).map(pd.Series(group).value_counts())>1).sum())
    out['paires'][label]=result
out['ordre_paires']=['zero','mini','low','discount','high','r','sign','e0','elow']
out['paires']={}
paired(t[pro&flex],'neg')
paired(t[pro&~flex],'fermes')
# Plafond ex post, sans produire de correction : somme des écarts absolus minimaux par cellule.
out['oracle']={}
for k,keys in [('vendeur',['seller_id']),('statut',['seller_id','price_firm']),
               ('neg',['seller_id']),('statut_mois',['seller_id','price_firm','early'])]:
    d=t[pro&flex] if k=='neg' else t[pro]
    floor=0
    for _,v in d.groupby(keys):
        r=np.sort(v.r.to_numpy()); half=len(r)//2
        floor+=r[len(r)-half:].sum()-r[:half].sum()
    out['oracle'][k]=dict(groupes=d.groupby(keys).ngroups,gain=(abs(d.r).sum()-floor)/len(t))
# Diversification : jamais de moyenne de prédictions provenant de deux partitions externes différentes.
w=load('campagne_p20/p20d_oof')
p=load('campagne_p21/p21a_fixed_oof')
f=labels(170319)
for h in (w,p):
    assert np.array_equal(h['idx'],np.arange(len(t))) and np.array_equal(h['fold'],f)
old,new,branch=w['S5'],w['new'],p['P20A']
assert max(abs(p['A_D_50_50']-(.5*branch+.25*old+.25*new)))<1e-9
out['graines']={}
for name,a,b in [('S5',old,new),('S8',.5*(branch+old),.5*(branch+new))]:
    e1=abs(y-a); e2=abs(y-b); avg=abs(y-(a+b)/2)
    delta=(e1+e2)/2-avg
    out['graines'][name]=dict(ancien=e1.mean(),autre=e2.mean(),moyenne=avg.mean(),diversite=delta.mean(),
      gain_vs_ancien=(e1-avg).mean(),plis=[(e1-avg)[f==j].mean() for j in range(1,6)],
      gain_vs_autre=(e2-avg).mean(),corr_res_neg=corr((y-a)[flex],(y-b)[flex]),
      divergence_neg=abs(a-b)[flex].mean(),part_pro=delta[pro].sum()/delta.sum())
def save():
    (D/'diagnostic.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda x:x.item())+'\n',encoding='utf8')
# Perte oracle bornée à zéro : fonction affine par morceaux, minimum à une rupture.
# Aucune estimation retenue ni appliquée. N'utiliser que les valeurs OOF déjà gelées.
for name,group in [('vendeur',['seller_id']),('statut',['seller_id','price_firm']),('neg',['seller_id'])]:
    g=t[pro&flex] if name=='neg' else t[pro]
    best=0.
    for _,v in g.groupby(group):
        cuts=np.r_[0.,v.r,-v.s9,100-v.s9]
        best+=np.abs(v.discount.to_numpy()[None,:]-np.clip(v.s9.to_numpy()[None,:]+cuts[:,None],0,100)).sum(1).min()
    out['oracle'][name]['gain_borne']=(abs(g.r).sum()-best)/len(t)
# Association conditionnelle des historiques bruts avec résultats et erreurs tenus à part.
# Seules les remises des AUTRES plis alimentent les historiques. Pas d'OOF empilées.
out['condition']={}
for mode in ['normal','avant']:
    for typ,m in [('neg',pro&flex),('fermes',pro&~flex)]:
        parts=[]
        for j in range(1,6):
            tr=t[m&(F!=j)];va=t[m&(F==j)]
            if mode=='avant':
                tr=tr[tr.early];va=va[~va.early]
            parts.append(va.join(aggregate(tr).add_prefix('h_'),on='seller_id'))
        g=pd.concat(parts).sort_index()
        for threshold in [5,10]:
            a=g[g.h_n>=threshold].copy()
            if len(a)<90:continue
            for detail,keys in [('voiture',[a.fold,a.reg_year.le(2011),pd.cut(a.prix,[0,50000,150000,np.inf]),
                  a.km.isna(),a.engine.gt(1.8)]),
                 ('marque',[a.fold,a.make,a.reg_year.le(2011),pd.cut(a.prix,[0,50000,150000,np.inf]),a.km.isna()]),
                 ('modele',[a.fold,a.make,a.model,a.reg_year.le(2011),a.km.isna()]),
                 ('modele_prix',[a.fold,a.make,a.model,a.reg_year.le(2011),a.km.isna(),pd.cut(a.prix,[0,50000,150000,np.inf])])]:
                codes=pd.factorize(pd.MultiIndex.from_arrays(keys))[0]
                keep=a.seller_id.groupby(codes).transform('nunique')>=2
                if keep.sum()<50:continue
                v=a[keep]
                cols=['h_'+k for k in metrics]+metrics+['r','sign','e0','elow']
                xc=v[cols]-v[cols].groupby(codes[keep]).transform('mean')
                # Produits centrés, statistiques descriptives, jamais injectés dans une prévision.
                def matched(c,k):
                    return corr(xc['h_'+c],xc[k])
                out['condition'][f'{typ}_{mode}_{threshold}_{detail}']=dict(n=len(v),ids=v.seller_id.nunique(),
                    cellules=len(set(codes[keep])),brut={c:matched(c,c) for c in metrics},
                    restant={c:matched(c,k) for c,k in [('zero','e0'),('low','elow'),('discount','r')]},
                    signe={c:matched(c,'sign') for c in metrics},
                    low_sign_par_pli=[corr(h.h_low,h.sign) for _,h in xc.groupby(v.fold)],
                    low_sign_sans_top=corr(xc.h_low[v.seller_id!=g.seller_id.value_counts().index[0]],
                                            xc.sign[v.seller_id!=g.seller_id.value_counts().index[0]]))
# Comparaison de la situation des historiques autour des seuils d'encodage.
out['soutien_detail']=[]
for j in range(1,6):
    h=t[pro&(F!=j)]
    q=t[pro&flex&(F==j)]
    n=q.seller_id.map(h.seller_id.value_counts()).fillna(0)
    nf=q.seller_id.map(h[h.price_firm==0].seller_id.value_counts()).fillna(0)
    out['soutien_detail'].append(dict(pli=j,n=len(q),dummy=(n>=10).sum(),isolation=(nf>=25).sum(),
                                     faible=((n>=10)&(nf<25)).sum()))
out['exposition']={}
for typ,m in [('pro',pro),('neg',pro&flex),('fermes',pro&~flex)]:
    g=t[m]
    out['exposition'][typ]=dict(n=len(g),ids=g.seller_id.nunique(),moyennes=g[metrics].mean().to_dict(),
        mediane=g.discount.median(),top=g.seller_id.value_counts().max())
for pth in ['research/submission8/prepare.py','research/submission9/prepare.py','research/campagne_p22/run.py',
    'kit/research_features.py','kit/research_advanced_candidates.py','kit/research_four_hypotheses.py',
    'kit/research_missingness_local_20261213.py','research/campagne_01/validation.py','research/campagne_01/decote.py',
    'research/campagne_p20/run_p20a.py','research/campagne_p20/run_p20d.py','research/campagne_p9/run_lambda_screen.py']:
    src(pth)
# Mesure de stabilité par fréquences, sans historique de résidus inter-plis.
out['robustesse']={}
for j in range(1,6):
    h=t[(F!=j)&pro&flex]; q=t[(F==j)&pro&flex]
    tab=aggregate(h)
    hold=q.join(tab.add_prefix('h_'),on='seller_id')
    out['robustesse'][str(j)]={}
    for low,hi in [(1,5),(5,10),(10,25),(25,9999)]:
        a=hold[hold.h_n.ge(low)&hold.h_n.lt(hi)]
        out['robustesse'][str(j)][str(low)]=dict(n=len(a),ecart=abs(a.h_low-a.low).mean(),
            brier_historique=((a.h_low-a.low)**2).mean(),brier_P22=(a.elow**2).mean(),
            brier_global=((h.low.mean()-a.low)**2).mean())
out['source_seuils']={}
for name,h in [('train',t[pro]),('neg',t[pro&flex])]:
    out['source_seuils'][name]={str(i):int((h.seller_id.value_counts()>=i).sum()) for i in [1,5,10,25,50]}
out['Brier']={}
for k in ['1','5','10','25','tous']:
    cells=[v for h in out['robustesse'].values() for key,v in h.items() if k=='tous' or key==k]
    out['Brier'][k]=dict(n=sum(v['n'] for v in cells),**{name:np.average([c[name] for c in cells],weights=[c['n'] for c in cells]) for name in ['brier_historique','brier_global','brier_P22']})
out['manifest']=json.loads(src('research/submission9/manifest.json').read_text())['p25bis_alpha']
assert out['manifest']==1.5
assert abs(out['loss']['all']['mae']-3.0999196723)<1e-9
# Sensibilité : historiques hors pli et cellules à la fois par véhicule et prix.
out['detail_seuil']={}
tabs=[]
for j in range(1,6):
    ref=t[pro&flex&(F!=j)]
    val=t[pro&flex&(F==j)]
    tabs.append(val.join(aggregate(ref).add_prefix('h_'),on='seller_id'))
d=pd.concat(tabs).sort_index()
for key,m in [('5_9',d.h_n.between(5,9)),('10_24',d.h_n.between(10,24)),('25+',d.h_n.ge(25)),
              ('10+',d.h_n.ge(10)),('5+',d.h_n.ge(5)),('1+',d.h_n.ge(1))]:
    h=d[m].copy()
    info=dict(n=len(h),vendeurs=h.seller_id.nunique(),cout=abs(h.r).sum()/len(t),
              low_sign=corr(h.h_low,h.sign),low_elow=corr(h.h_low,h.elow))
    for detail,ks in [('large',[h.fold,h.reg_year.le(2011),h.km.isna(),pd.cut(h.prix,[0,50000,150000,np.inf]),h.engine.gt(1.8)]),
                      ('fin',[h.fold,h.make,h.model,h.reg_year.le(2011),h.km.isna(),pd.cut(h.prix,[0,50000,150000,np.inf])])]:
        codes=pd.factorize(pd.MultiIndex.from_arrays(ks))[0]
        keep=h.seller_id.groupby(codes).transform('nunique')>=2
        a=h[keep]
        v=a[['sign','h_low','elow']]
        centered=v-v.groupby(codes[keep]).transform('mean')
        byid=[]
        for sid in a.seller_id.unique():
            m2=(a.seller_id!=sid).to_numpy()
            sub=v.iloc[m2]
            r=sub-sub.groupby(codes[keep][m2]).transform('mean')
            if len(r)>2 and r.h_low.std()>0:byid.append(corr(r.h_low,r.sign))
        info[detail]=dict(n=len(a),ids=a.seller_id.nunique(),cout=abs(a.r).sum()/len(t),
            sign=corr(centered.h_low,centered.sign),elow=corr(centered.h_low,centered.elow),
            retrait=[min(byid),max(byid)] if byid else [])
    out['detail_seuil'][key]=info
# Autres valeurs de référence et résultats historiques du dépôt.
out['anciens']={}
for key in ['feature_research_results_20261212','peer_prediction_results_20261212',
            'specialist_research_results_20261212','expert_feature_results_20261213','four_hypotheses_results_20261213']:
    rows=json.loads(src('models/'+key+'.json').read_text(encoding='utf8'))
    for v in rows:
        if 'mae_mean' in v:
            out['anciens'][str(v['seed'])+' '+v['model']]=v['mae_mean']
        if 'peer_group_only' in v:
            for r in v['peer_group_only']:
                if 'seller_id' in r['peer']:out['anciens'][str(v['seed'])+' '+r['peer']]=r['mae']
        for r in v.get('results',[]):
            if r['model'] in ['by_both','by_seller','by_firm','age_usage_seller','age_usage']:
                out['anciens'][str(v['seed'])+' '+r['model']]=r.get('mae',r.get('oof_mae'))
        for r in v.get('experiments',[]):
            if r['hypothesis']=='seller_professionalism':out['anciens'][v['protocol']+' gain profession']=r['gain_vs_baseline']
save()
