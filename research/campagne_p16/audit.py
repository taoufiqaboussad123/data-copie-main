"""P16 : statistiques descriptives, aucune estimation de prédicteur."""
from pathlib import Path
import os,hashlib,json
D=Path(__file__).resolve().parent
os.chdir(D.parents[1])
import pandas as pd,numpy as np
from scipy.stats import chisquare,spearmanr
audit=json.loads((D.parent/'campagne_p12/audit.json').read_text())
inputs={p:h for p,h in audit['entrees'].items() if not p.startswith('submissions/')}
inputs['data/test.csv']='16fb354440f41216043d00b0fd4933fba2c4533d6dee06e96350363db2b90241'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for p,h in inputs.items():assert sha(p)==h
import pandas as pd,numpy as np
from pathlib import Path
t,u=[pd.read_csv('data/'+n+'.csv') for n in ('train','test')]
def read(file,key):
 with np.load('research/'+file) as z:
  assert np.array_equal(np.sort(z['idx']),np.arange(5000))
  return z[key][np.argsort(z['idx'])]
a=read('campagne_p9/lambda12_oof_predictions.npz','lambda1')
b=read('campagne_p10/rank2_full_oof_predictions.npz','rank2')
logv=read('campagne_p10/rank2_full_oof_predictions.npz','log_net_rank0')
def prep(t):
 t=t.copy()
 t['p']=t.price_mad.where(t.price_mad>=1000,t.price_mad*1000)
 t['eng']=t.engine_l.where(t.engine_l<=10,t.engine_l/1000)
 t['opt']=t.filter(regex='^opt_').sum(axis=1)
 t['miss']=t.km.isna()
 t['absent']=t[['service_history','version','seats','doors','body_type','color']].isna().sum(axis=1)
 t['modelkey']=t.make+'|'+t.model
 return t
t,u=prep(t),prep(u)
t['pred']=(a+b)/2
t['e']=t.discount-t.pred
t['loss']=abs(t.e)
t['sign']=np.sign(t.e)
t['high']=t.discount.ge(15)
t['low']=t.discount.le(.3)
t['gap']=np.log(t.p)-logv
f=t[t.price_firm==0].copy()
def tab(x,g):
 print(x.groupby(g,observed=True,dropna=False).agg(n=('p','size'),p=('p','median'),km=('miss','mean'),y=('discount','median'),pr=('pred','median'),mae=('loss','mean'),e=('e','median'),s=('sign','mean'),hi=('high','mean'),low=('low','mean')).round(3).to_string())

fold=read('campagne_p9/lambda12_oof_predictions.npz','fold')
assert np.array_equal(fold,read('campagne_p10/rank2_full_oof_predictions.npz','fold'))
assert abs(t.loss.mean()-3.1590342974982013)<1e-10
assert t.id.is_unique and u.id.is_unique and not t.id.isin(u.id).any() and u.n_messages.isna().all()
t['fold']=fold
t['pos']=t.discount.gt(0)
t['zero']=t.discount.eq(0)
t['large']=t.loss.gt(10)
t['old']=t.reg_year.le(2011)
t['photos']=pd.cut(t.n_photos,[-1,2,5,10],labels=['0–2','3–5','6–10'])
t['history']=t.service_history.fillna('absent')
t['above']=t.e.gt(0)
t['below']=t.e.lt(0)
t['amount']=t.discount.where(t.discount>.3)
t['classgap']=pd.cut(t.gap,[-np.inf,-.15,0,.15,.3,np.inf],labels=['≤ −0,15','−0,15 à 0','0 à 0,15','0,15 à 0,30','> 0,30'])
f=t[t.price_firm.eq(0)].copy()
def export(name,x):
 x.to_csv(D/(name+'.csv'),index=False,float_format='%.8f')
 return x
def group(x,keys,name):
 return export(name,x.groupby(keys,dropna=False,observed=True).agg(n=('e','size'),sellers=('seller_id','nunique'),zero=('zero','mean'),low=('low','mean'),amount_n=('amount','count'),amount_med=('amount','median'),high_n=('high','sum'),high=('high','mean'),y=('discount','median'),pred=('pred','median'),med_res=('e','median'),above=('above','mean'),below=('below','mean'),mae=('loss','mean'),loss_sum=('loss','sum'),hard=('large','mean'),rate_miss=('miss','mean'),rate_old=('old','mean')).reset_index())
def interval(x,cluster,values):
 # Une observation par ligne, rééchantillonnage commun aux colonnes. NaN exclus séparément.
 codes=pd.factorize(x[cluster])[0]
 m=np.column_stack([np.asarray(v,dtype=float) for v in values])
 z=np.column_stack([np.bincount(codes,weights=w) for col in m.T for w in (np.nan_to_num(col),np.isfinite(col).astype(float))])
 rng=np.random.default_rng(16016)
 results=[]
 for j in range(40):
  zz=z[rng.integers(0,len(z),(100,len(z)))].sum(axis=1)
  results.append(zz[:,::2]/np.maximum(zz[:,1::2],1))
 return np.vstack(results)
ci=[]
def record(key,estimate,boot):
 low,high=np.quantile(boot,[.025,.975])
 ci.append(dict(mesure=key,valeur=estimate,bas=low,haut=high))
def contrast(x,c,g1,g2,col,key):
 z=x[x[c].isin([g1,g2])].copy()
 arr=[z[col].where(z[c]==g) for g in [g1,g2]]
 bs=interval(z,'seller_id',arr)
 record(key,arr[0].mean()-arr[1].mean(),bs[:,0]-bs[:,1])
# 1. Mesures de profil et cohérence des vendeurs
profiles=[]; sellers=[]; rounding=[]
for table,x in [('train',t),('test',u)]:
 for name in ['price_firm','seller_type','km','version','service_history','body_type','color','fuel','gearbox','seats','doors','n_messages','modelkey','opt','p','eng','n_photos','title_length','desc_length','seller_n_ads','phone_verified','origin','first_owner','post_month','ad_hour','ad_weekday','seller_since_months','city','reg_year','fiscal_power','lat','lon']:
  v=x[name];profiles.append(dict(table=table,champ=name,n=len(v),missing=v.isna().sum(),distinct=v.nunique(),unknown=(v.notna()&~v.isin(t[name])).sum(),median=v.median() if pd.api.types.is_numeric_dtype(v) else np.nan))
 h=x[x.seller_type.eq('dealer')];g=h.groupby(['seller_id','post_month'])
 multi=g.size()>1; spread=g.seller_since_months.max()-g.seller_since_months.min()
 for col in ['seller_since_months','seller_n_ads','phone_verified','city']:
  changed=g[col].nunique()>1
  sellers.append(dict(table=table,variable=col,n=len(h),sellers=h.seller_id.nunique(),groups=multi.sum(),changed_groups=changed.sum(),rows=g.size()[multi].sum(),changed_rows=g.size()[changed].sum(),median_range=spread[multi].median() if col=='seller_since_months' else np.nan))
 for col in ['p','km']:
  v=x.loc[x[col].gt(0),col]; counts=(v%5000).value_counts().sort_index()
  assert (v%500==0).all()
  rounding.append(dict(table=table,champ=col,n=len(v),zero=x[col].eq(0).sum(),p_uniform=chisquare(counts).pvalue,**{str(int(k)):int(a) for k,a in counts.items()}))
export('profil',pd.DataFrame(profiles));export('vendeurs',pd.DataFrame(sellers));export('grilles',pd.DataFrame(rounding))
group(f,['seller_type','photos'],'photos')
group(f,['seller_type','history','photos'],'croisements')
group(f,['seller_type','history'],'entretien')
group(t[t.price_firm.eq(1)],['seller_type','photos'],'fermes')
for typ,x in f.groupby('seller_type'):
 for c in ['zero','high','above','below']:
  contrast(x,'photos','6–10','0–2',c,typ+' photos haut-bas '+c)
  contrast(x,'history','non','oui',c,typ+' entretien non-oui '+c)
# Comparaison dans des strates communes de véhicules / prix. Pondérations harmoniques.
def standard(x,field,l,r,strata,metric):
 z=x[x[field].isin([l,r])]
 agg=z.groupby(strata+[field],observed=True)[metric].agg(['size','mean']).unstack(field).dropna()
 a,b=agg['size'][l],agg['size'][r]
 return len(agg),int((a+b).sum()),np.average(agg['mean'][l]-agg['mean'][r],weights=a*b/(a+b))
f['agecat']=pd.cut(f.reg_year,[1990,2006,2011,2015,2018])
f['level']=pd.cut(f.p,[0,50000,100000,200000,np.inf])
st=[]
for typ,x in f.groupby('seller_type'):
 for field,l,r,extra in [('photos','6–10','0–2','history'),('history','non','oui','photos')]:
  for metric in ['zero','high','above','below','loss']:
   ng,nc,delta=standard(x,field,l,r,['agecat','level','miss',extra],metric)
   st.append(dict(type=typ,contraste=field,metric=metric,groups=ng,n=nc,delta=delta))
export('standardisation',pd.DataFrame(st))
group(f,['old','miss','classgap'],'ecart')
group(f,['old','miss','seller_type'],'profils')
group(f,['fold','history'],'entretien_plis')
# Borne descriptive calculée sur les résultats connus. Aucun correcteur sauvegardé.
limits=[]
for cols in [['history'],['history','seller_type'],['history','seller_type','photos'],['history','seller_type','photos','miss']]:
 g=f.groupby(cols,observed=True)
 med=g.e.transform('median')
 limits.append(dict(champs='+'.join(cols),groupes=g.ngroups,min_n=g.size().min(),gain_oracle=(f.loss-abs(f.e-med)).sum()/len(t)))
export('plafond',pd.DataFrame(limits))
# 2. Comparables indépendants des variables d’annonce, sans imputation
keys=['modelkey','reg_year','eng','fuel','gearbox']
def pairs(f):
 x=f.dropna(subset=keys+['km']).reset_index()
 l=x.merge(x,on=keys,suffixes=('','_2'))
 l=l[(l.p>l.p_2)&(l.seller_id!=l.seller_id_2)].copy()
 l['inc']=l.discount>l.discount_2;l['diff']=l.discount-l.discount_2;l['contrast']=np.log(l.p/l.p_2);l['pred_diff']=l.pred-l.pred_2;l['err']=l['diff']-l.pred_diff
 l['dist']=l.km-l.km_2
 l['d']=pd.cut(l.dist,[-1e6,-30000,-10000,10000,30000,1e6])
 l['bin']=pd.cut(l.contrast,[0,.1,.2,10])
 return l
l=pairs(f)

l['samefold']=l.fold.eq(l.fold_2)
l['sametype']=l.seller_type.eq(l.seller_type_2)
l['km_group']=pd.cut(l.dist,[-np.inf,-30000,30000,np.inf],labels=['moins','proche','plus'])
l['pair']=l['bin'].astype(str)
l['model']=l.modelkey
def pairtab(l,name):
 return export(name,l.groupby(['km_group','bin'],observed=True).agg(n=('inc','size'),models=('model','nunique'),inc=('inc','mean'),obs=('diff','mean'),p12=('pred_diff','mean'),err=('err','mean')).reset_index())
pairtab(l,'paires')
pairtab(l[l.sametype],'paires_meme_type')
pairtab(l[l.samefold],'paires_meme_pli')
for label,sub in [('large',l[(l.contrast>.2)&l.km_group.eq('proche')]),('petit',l[(l.contrast<=.1)&l.km_group.eq('proche')])]:
 boot=interval(sub,'modelkey',[sub.inc,sub.err])
 record(label+' concordance',sub.inc.mean(),boot[:,0])
 record(label+' ecart_residuel',sub.err.mean(),boot[:,1])
z=u[u.price_firm.eq(0)].dropna(subset=keys+['km']).reset_index().merge(f.dropna(subset=keys+['km']),on=keys,suffixes=('','_2'))
z=z[z.seller_id!=z.seller_id_2]
# 3. Disponibilité, difficulté, messages uniquement descriptifs
t['difficulty']=pd.cut(t.loss,[-1,1,5,10,100],labels=['≤ 1','1–5','5–10','> 10'])
group(t,['difficulty'],'difficulte')
group(t[t.price_firm.eq(0)],['difficulty'],'difficulte_neg')
group(t,['price_firm','miss','old'],'charge')
f['zone']=pd.cut(f.pred,[-1,2,5,8,12,100],labels=['≤ 2','2–5','5–8','8–12','> 12'])
f['messages']=pd.cut(f.n_messages,[-1,3,8,20,np.inf],labels=['0–3','4–8','9–20','> 20'])
group(f,['zone','messages'],'messages')
group(t,[pd.cut(t.n_messages,[-1,3,8,20,np.inf]).rename('classe')],'messages_global')
group(f,['miss',f.version.isna().rename('version_absente')],'version')
# Diagnostic de couverture de la chaîne de variables.
visibility=[]
for name in ['version','model','modelkey','seller_id','color','make','city']:
 freq=t[name].value_counts()
 for tag,x in [('train',t),('test',u)]:
  a0=x[name].dropna().map(freq).fillna(0)
  visibility.append(dict(table=tag,champ=name,n=len(a0),inconnu=(a0==0).sum(),rare=((a0>0)&(a0<10)).sum(),frequent=(a0>=10).sum(),absent=x[name].isna().sum()))
export('visibilite',pd.DataFrame(visibility))
# 4. Développement répété, gain sur les deux premiers plis vs les trois suivants.
p9=pd.read_csv(D.parent/'campagne_p9/full_oof_fold_scores.csv')
p10=json.loads((D.parent/'campagne_p10/rank2_full_summary.json').read_text())['folds']
gains=pd.DataFrame(dict(pli=p9.fold,P9=p9.gain_lambda2,P10=[r['gain_rank2'] for r in p10],
 P12=[(abs(t.discount-a)-t.loss)[fold==i].mean() for i in range(1,6)]))
export('decoupage',gains)
test_pairs=z
checks=[]
for tag,raw in [('train',t),('test',u)]:
 x=raw.dropna(subset=keys)
 for cmp,one,two in [('km',x.miss,~x.miss),('entretien',x.service_history.eq('non'),x.service_history.eq('oui'))]:
  link=x[one].reset_index().merge(x[two].reset_index(),on=keys,suffixes=('','_2'))
  link=link[link.seller_id!=link.seller_id_2].copy()
  ng=link[(link.price_firm==0)&(link.price_firm_2==0)]
  subsets=[('tous',link),('type',link[link.seller_type==link.seller_type_2]),('nego',ng)]
  if cmp=='entretien':
   subsets.append(('strict',ng[ng.seller_type.eq(ng.seller_type_2)&(ng.km-ng.km_2).abs().le(30000)]))
   if tag=='train': subsets.append(('meme_pli',ng[ng.fold.eq(ng.fold_2)]))
  for key,sel in subsets:
   z=sel.copy()
   z['logratio']=np.log(z.p/z.p_2)
   z['cheaper']=z.p.lt(z.p_2)
   item=dict(table=tag,contraste=cmp,restriction=key,paires=len(z),gauche=z['index'].nunique(),droite=z.index_2.nunique(),modeles=z.modelkey.nunique(),
       plus_bas=z.cheaper.mean(),ratio_med=np.expm1(z.logratio.median()),log_mean=z.logratio.mean())
   cols=['cheaper','logratio']
   if tag=='train':
    z['delta']=z.discount-z.discount_2
    z['de']=z.e-z.e_2
    cols+=['delta','de']
    item.update(y=z.delta.mean(),p12=(z.pred-z.pred_2).mean(),res=z.de.mean())
   boot=interval(z,'modelkey',[z[c] for c in cols])
   for j,c0 in enumerate(cols):record(tag+' '+cmp+' '+key+' '+c0,z[c0].mean(),boot[:,j])
   checks.append(item)
export('contrastes',pd.DataFrame(checks))
z=test_pairs
export('intervalles',pd.DataFrame(ci))
res={'n_train':len(t),'n_test':len(u),'mae':t.loss.mean(),'n_paires':len(l),'n_distinct':len(set(l['index'])|set(l.index_2)),'test_paires':z['index'].nunique(),'test_proche':z.loc[abs(z.km-z.km_2)<=30000,'index'].nunique(),
 'grille_remise':((t.discount[t.discount>.3]*10).round().astype(int)%3).value_counts().sort_index().to_list(),
 'nzero':int(t.zero.sum()),'n03':int(t.discount.eq(.3).sum()),'correlations':{},'options':{},'inputs':inputs}
for tag,x in [('train',t),('test',u)]:
 last=x.filter(regex='^opt_').iloc[:,9:].sum(axis=1).gt(0)
 res['options'][tag]=[int((mask&last).sum()) for mask in [x.opt.le(2),x.opt.gt(2)]]+[int(x.opt.le(2).sum()),int(x.opt.gt(2).sum())]
 h=x[x.seller_type.eq('dealer')].groupby('seller_id').seller_n_ads.agg(['size','median'])
 res['correlations'][tag]={'vol':h['size'].corr(h['median'],method='spearman'),'fiscal':x.eng.corr(x.fiscal_power,method='spearman'),'title':x.title_length.corr(x.version.str.len(),method='spearman'),'miss_max':x[['seats','doors','version','color','body_type','km','service_history']].isna().corr().where(np.triu(np.ones((7,7)),1).astype(bool)).abs().max().max()}
for grp,x in [('tous',t),*list(t.groupby('seller_type'))]:
 res['correlations'][grp]={k:x[k].corr(x.discount,method='spearman') for k in ['desc_length','n_photos','seller_n_ads']}
group(f,[f.opt.le(2).rename('peu_options')],'options')
(D/'resume.json').write_text(json.dumps(res,indent=2,default=int),encoding='utf8')
print(json.dumps(res,default=int))
