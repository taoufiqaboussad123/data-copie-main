"""Audit descriptif uniquement. Aucun import des pipelines historiques."""
from pathlib import Path
import hashlib, json, sys
import pandas as pd
import numpy as np

D = Path(__file__).resolve().parent
R = D.parents[1]
O = dict(versions=[sys.version, pd.__version__, np.__version__], sha256={})


def source(name):
    f = R/name
    O['sha256'][name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return f


def archive(name):
    with np.load(source('research/'+name+'.npz'), allow_pickle=False) as a:
        return dict(a)


def folds(seed):
    # Reconstitution exacte du KFold mélangé des archives de développement
    ids = np.random.RandomState(seed).permutation(5000)
    f = np.empty(5000, int)
    f[ids] = np.repeat(np.arange(1, 6), 1000)
    return f


t, u = [pd.read_csv(source('data/'+name+'.csv'), usecols=lambda c: c != 'n_messages')
        for name in ('train','test')]
assert O['sha256']['data/train.csv']=='a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0'
n=len(t)
assert (n,len(u))==(5000,3000) and t.id.is_unique and u.id.is_unique and not t.id.isin(u.id).any()
assert set(t)-{'discount'}==set(u)
assert pd.read_csv(source('data/sample_submission.csv')).id.equals(u.id)
f=folds(220319)
a,b=[archive('campagne_p'+j+'/oof_aligned') for j in ('31','32')]
for z in (a,b):
    assert np.array_equal(z['id'],t.id) and np.array_equal(z['idx'],np.arange(n))
    assert np.array_equal(z['fold'],f)
p=a['s9']
y=t.discount.to_numpy()
r=y-p
e=abs(r)
neg=t.price_firm.to_numpy()==0
pr=t.seller_type.to_numpy()=='private'
old=t.reg_year.to_numpy()<=2011
miss=t.km.isna().to_numpy()
s8,q,p0,pm=np.empty((4,n))
for j in range(1,6):
    z=archive(f'campagne_p22/fold_{j}')
    i=z['idx']
    assert np.array_equal(i,np.flatnonzero(f==j))
    s8[i],q[i],p0[i],pm[i]=[z[k] for k in ('s8','shared','p0_shared','pm_shared')]
assert np.max(abs(p-.75*s8-.25*q))<1e-10 and np.array_equal(p,b['s9'])
v=archive('submission9/predictions')
w=archive('submission8/branch_predictions')
sub=pd.read_csv(source('submissions/submission9_blend_p26.csv'))
for ids in (v['id'],w['id'],sub.id):
    assert np.array_equal(ids,u.id)
check=[abs(v['s8']-(.5*w['A']+.25*w['historical']+.25*w['diversified'])).max(),
       abs(v['s8']-v['p25bis']).max(),abs(sub.discount-.75*v['s8']-.25*v['p22_shared']).max()]
assert max(check)<1e-10
O['parite_test_max_S8_bis_S9']=check
O['cible']=dict(zero=sum(y==0),minimal=sum(y==.3),intermediaire=sum((y>0)&(y<.3)),
                dixiemes=sum(np.isclose(y*10,np.round(y*10))),max=y.max(),mean=y.mean(),median=np.median(y))
models=dict(S9=p,S8=s8,P22=q,P29M=a['p29_mass'],P29T=a['p29_truncated'],
            Cat=b['cat_native'],P26=a['p26_adaptive'],P31=a['s9_75_mass_25'])
O['modeles']={}
for name,h in models.items():
    assert np.isfinite(h).all()
    d=abs(y-h)-e
    O['modeles'][name]=dict(mae=abs(y-h).mean(),mae_neg=abs(y-h)[neg].mean(),
        ecart_S9_par_pli=[d[f==j].mean() for j in range(1,6)],
        corr_res_neg=np.corrcoef(r[neg],(y-h)[neg])[0,1],
        corr_pertes_neg=np.corrcoef(e[neg],abs(y-h)[neg])[0,1])
O['enveloppes']={}
for keys in [('S8','P22'),('S8','P22','P29M','P29T','Cat')]:
    mat=np.stack([models[k] for k in keys])
    lo,hi=mat.min(0),mat.max(0)
    loss=np.maximum(0,np.maximum(lo-y,y-hi))
    O['enveloppes']['+'.join(keys)]=dict(oracle_convexe=loss.mean(),oracle_choix=abs(mat-y).min(0).mean(),
        dessus=sum(y>hi),dessous=sum(y<lo),largeur=(hi-lo).mean(),
        perte_dessus=np.maximum(y-hi,0).mean(),perte_dessous=np.maximum(lo-y,0).mean(),
        perte_commune_15=loss[y>=15].sum()/n)
O['objectifs']={str(g):dict(delta=e.mean()-g,total=e.sum()-n*g,relatif=1-g/e.mean()) for g in [3,2.9,2.8,2.7]}


def stats(m):
    return dict(n=sum(m),mae=e[m].mean(),part=e[m].sum()/e.sum(),contribution=e[m].sum()/n,
        biais=r[m].mean(),mediane=np.median(r[m]),sous=(r[m]>0).mean(),sur=(r[m]<0).mean(),
        faible=(y[m]<=.3).mean(),fort=(y[m]>=15).mean(),pred=p[m].mean(),
        gain_requis_seul={g:d['total']/sum(m) for g,d in O['objectifs'].items()})


S={'total':np.ones(n,bool),'neg':neg,'ferme':~neg,'ancien_neg':old&neg,'ancien_neg_sans':old&neg&miss}
for i,x in [('part',pr),('pro',~pr)]:
    for j,h in [('ferme',~neg),('neg',neg)]:
        S[i+j]=x&h
        for k,c in [('ancien',old),('recent',~old)]:
            for l,d in [('sans',miss),('km',~miss)]:
                S['_'.join([i,j,k,l])]=x&h&c&d
for label,arr,edges in [('Y',y,[0,.3,.4,5,10,15,20,101]),('S9',p,[0,.3,1,3,5,8,12,16,101])]:
    for L,H in zip(edges,edges[1:]):
        S[f'{label}[{L},{H})']=(arr>=L)&(arr<H)
S['Y15']=y>=15
S['S9_15']=p>=15
for j in range(1,6):
    S['pli'+str(j)]=f==j
O['segments']={k:stats(m) for k,m in S.items() if m.any()}
O['seuils']={}
# |y-p| est la longueur traversée entre y et p
edges=[0,.3,3,6,10,15,20,40]
for L,H in zip(edges,edges[1:]):
    delta=np.clip(y,L,H)-np.clip(p,L,H)
    O['seuils'][str(L)]=dict(fin=H,sous=np.maximum(delta,0).mean(),sur=np.maximum(-delta,0).mean(),
        mae=abs(delta).mean(),depasse_reel=sum(y> L),depasse_predit=sum(p>L),
        vrais_positifs=sum((p>L)&(y>L)),neg=abs(delta[neg]).sum()/n)
assert abs(sum(d['mae'] for d in O['seuils'].values())-e.mean())<1e-9
O['derive']={}
for k in u.columns.drop('id'):
    x,z=t[k],u[k]
    out=dict(na_train=x.isna().mean(),na_test=z.isna().mean(),distinct=x.nunique(),
             nouveau=(~z.isin(x)&z.notna()).mean())
    if pd.api.types.is_numeric_dtype(x):
        out.update(smd=(z.mean()-x.mean())/np.sqrt((z.var()+x.var())/2))
    if x.nunique()<100 or k in ('seller_id','version','model'):
        out['TV']=x.value_counts(normalize=True,dropna=False).sub(z.value_counts(normalize=True,dropna=False),fill_value=0).abs().sum()/2
    O['derive'][k]=out
O['recouvrement']={}
for cols in [['seller_id'],['make','model'],['make','model','reg_year'],['version'],['make','model','reg_year','km','price_mad'],list(u.columns.drop('id'))]:
    x,z=[pd.util.hash_pandas_object(d[cols],index=False) for d in (t,u)]
    count=np.zeros(n,int)
    for j in range(1,6):
        count[f==j]=x[f==j].map(x[f!=j].value_counts()).fillna(0)
    ct=z.map(x.value_counts()).fillna(0)
    if cols==['make','model']:
        support=count
    if cols==['seller_id']:
        seen=count>0
    O['recouvrement']['+'.join(cols) if len(cols)<10 else 'complet']=dict(
        train_doublons=x.duplicated().sum(),oof=(count>0).mean(),test=(ct>0).mean(),
        oof_5=(count>=5).mean(),test_5=(ct>=5).mean())
O['vendeurs']={}
for typ in ['dealer','private']:
    m=t.seller_type.eq(typ)
    h=u.seller_type.eq(typ)
    freq=t[m].seller_id.value_counts()
    O['vendeurs'][typ]=dict(ids=len(freq),max=freq.max(),effectif_kish=freq.sum()**2/(freq**2).sum(),
        oof=seen[m].mean(),test=u.seller_id[h].isin(t.seller_id).mean(),
        variation={k:int((t[m].groupby('seller_id')[k].nunique()>1).sum()) for k in ['city','phone_verified','seller_n_ads','seller_since_months']})
def cell(d):
    return d.seller_type+'_'+d.price_firm.astype(str)+'_'+d.reg_year.le(2011).astype(str)+'_'+d.km.isna().astype(str)
wt=cell(u).value_counts(normalize=True)
mu=pd.Series(e).groupby(cell(t)).mean()
assert set(wt.index)==set(mu.index)
O['composition']=dict(mae_standardisee=(wt*mu).sum(),test=wt.to_dict(),train=cell(t).value_counts(normalize=True).to_dict())
# Diagnostic de précision d'auxiliaires sur leurs propres plis
aux=archive('campagne_p20/p20a_aux_oof')
ab=archive('campagne_p20/p20a_oof_aligned')
for z in [aux,ab]:
    assert np.array_equal(z['idx'],np.arange(n)) and np.array_equal(z['fold'],folds(170319))
A,B,G=[aux[k] for k in ('A','B','G_net')]
net=-np.log1p(-y/100)
O['aux_identite']=max(abs(G-A-B))
O['aux']={}
for k,m in dict(tous=neg,ancien=neg&old,recent=neg&~old,absent=neg&miss,
                connu=neg&~miss,rare=neg&(support<5),frequent=neg&(support>=5)).items():
    O['aux'][k]=dict(n=sum(m),mae_log_affiche=abs(A[m]).mean(),mae_log_net=abs(G[m]-net[m]).mean(),
        mae_log_remise=abs(B[m]-net[m]).mean(),med_log_remise=np.median(net[m]),
        corr_B=np.corrcoef(B[m],net[m])[0,1],corr_A=np.corrcoef(A[m],net[m])[0,1],
        negatif_B=(B[m]<0).mean(),mae_AB=abs(ab['S5_A_plus_B'][m]-y[m]).mean(),
        mae_G=abs(ab['S5_Gnet'][m]-y[m]).mean())
O['masses']={}
low=p0+(1-p0)*pm
for k,m in dict(neg=neg,ferme=~neg,ambigu=neg&(low>=.35)&(low<=.65),bas=neg&(low<.35),haut=neg&(low>.65)).items():
    O['masses'][k]=dict(**stats(m),proba=low[m].mean(),brier=((low[m]-(y[m]<=.3))**2).mean(),
                       p0=p0[m].mean(),zero=(y[m]==0).mean())
# Paires distinctes du même pli, négociables. Pas de réutilisation prédictive.
O['paires']={}
ix=np.flatnonzero(neg)
I,J=np.triu_indices(len(ix),1)
keep=f[ix[I]]==f[ix[J]]
I,J=ix[I[keep]],ix[J[keep]]
del keep
def same(col):
    x=t[col].to_numpy()
    return x[I]==x[J]
def pairs(mask):
    i,j=I[mask],J[mask]
    return dict(n=len(i),lignes=len(np.unique(np.r_[i,j])),corr=np.corrcoef(r[i],r[j])[0,1],
                corr_signe=np.corrcoef(np.sign(r[i]),np.sign(r[j]))[0,1],
                produit=np.mean(r[i]*r[j]))
dealer=~pr[I]&~pr[J]
similar=(pr[I]==pr[J])&(old[I]==old[J])&(miss[I]==miss[J])
mm=same('make')&same('model')
for k,m in dict(pro_meme=dealer&same('seller_id'),pro_autre=dealer&~same('seller_id'),
                modele=similar&mm,marque=similar&same('make')&~mm,
                ville=similar&same('city')&~same('seller_id'),autre=similar&~same('city')&~same('seller_id'),
                version=similar&same('version')&t.version.notna().to_numpy()[I]).items():
    if m.sum()>2:
        O['paires'][k]=pairs(m)

def save():
    (D/'DIAGNOSTIC.json').write_text(json.dumps(O,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda v:v.item())+'\n',encoding='utf-8')
# Minoration de toute perte convexe par les plans d'appui de deux archives.
O['bornes']={}
for anchor in ('S9','P31'):
    h=models[anchor]
    grad=np.sign(y-h)
    for names in [('S8','P22'),('S8','P22','P29M','P29T','Cat')]:
        # Pour chaque sommet j, |y-x| >= sign(y-h)*(y-x).
        terms=np.array([e-grad*(y-models[k]) for k in names])
        cuts={'global':np.zeros(n),'vendeur_statut':pr*2+neg,
              '16':cell(t),'16_masse':cell(t)+'_'+pd.Series(np.digitize(low,[.35,.65])).astype(str),
              'pli':f}
        O['bornes'][anchor+'_'+'+'.join(names)]=dict(
            sommets=dict(zip(names,terms.mean(axis=1))),
            plafonds={k:sum(terms[:,mask].sum(axis=1).max() for mask in pd.Series(v).groupby(v).indices.values())/n
                      for k,v in cuts.items()})
# Précision des strates d'annonces et de prix, sans ajustement.
O['contrastes']={}
for label,m in dict(tous=neg,bas=neg&(low<.35),ambigu=neg&(low>=.35)&(low<=.65),
                    moyen=neg&(p>=5)&(p<12),ancien=old&neg).items():
    for k,mask in dict(oui=t.service_history.eq('oui').to_numpy(),non=t.service_history.eq('non').to_numpy(),
                       absent=t.service_history.isna().to_numpy(),pro=~pr,part=pr,
                       km=~miss,sans=miss).items():
        g=m&mask
        O['contrastes'][label+'_'+k]=dict(**stats(g),signe_pli=[np.sign(r[g&(f==j)]).mean() for j in range(1,6)],
            proba=low[g].mean())
O['prix']={}
err=y-ab['S5_A_plus_B']
for k,mask in dict(km=~miss,sans=miss).items():
    for j in range(5):
        m=neg&mask&(np.digitize(A,[-.2,-.05,.05,.2])==j)
        O['prix'][k+str(j)]=dict(n=m.sum(),faible=(y[m]<=.3).mean(),fort=(y[m]>=15).mean(),
            Y=np.median(y[m]),pred=np.median(ab['S5_A_plus_B'][m]),res=np.median(err[m]),
            signe=np.sign(err[m]).mean(),signes=[np.sign(err[m&(aux['fold']==l)]).mean() for l in range(1,6)])
# Support des versions hors valeurs absentes
present=t.version.notna()
seen_version=np.zeros(n,bool)
for j in range(1,6):
    seen_version[f==j]=t.version[f==j].isin(t.version[f!=j])
O['version_presente']=dict(oof=seen_version[present].mean(),test=u.version.dropna().isin(t.version).mean())
# Comparaison de variances sandwich descriptives des gains à prédictions figées.
O['incertitude']={}
for k in ['S8','P31']:
    gain=abs(models[k]-y)-e
    out={}
    for key,lab in dict(ligne=t.id,vendeur=t.seller_id,modele=t.make+'|'+t.model,pli=f).items():
        sums=pd.Series(gain-gain.mean()).groupby(lab).sum()
        out[key]=np.linalg.norm(sums)/n*np.sqrt(len(sums)/(len(sums)-1))
    O['incertitude'][k]=dict(delta=gain.mean(),se=out)
O['seuils_consensus']={}
for th in [3,6,10,15,20]:
    pred=np.stack([models[k] for k in ['S8','P22','P29M','P29T','Cat']])
    O['seuils_consensus'][str(th)]=dict(oublis_communs=sum((y>th)&(pred.max(0)<=th)),
        oublis_S9=sum((y>th)&(p<=th)),fausses_alertes_communes=sum((y<=th)&(pred.min(0)>th)),
        fausses_alertes_S9=sum((y<=th)&(p>th)))
# Contrastes descriptifs à composition comparable. Poids de recouvrement.
def compare(left,right,keys,metrics):
    z=pd.DataFrame(dict(**metrics,side=left.astype(int)))
    z=z.loc[left|right].copy()
    z['cell']=pd.Series(list(zip(*keys)),index=t.index).loc[z.index]
    g=z.groupby(['cell','side'])
    size=g.size().unstack(fill_value=0)
    wgt=size.min(axis=1)
    wgt=wgt[wgt>=3]
    result=dict(strates=len(wgt),poids=wgt.sum(),couverture=size.loc[wgt.index].sum().sum())
    for k in metrics:
        means=g[k].mean().unstack().loc[wgt.index]
        result[k]=np.average(means[1]-means[0],weights=wgt)
    return result


O['appariement']={}
for label,g in dict(bas=neg&(low<.35),tous=neg).items():
    O['appariement'][label]=compare(g&t.service_history.eq('non').to_numpy(),g&t.service_history.eq('oui').to_numpy(),
        [pr,old,miss,np.digitize(p,[3,6,10,15]),np.digitize(low,[.2,.35,.65])],
        dict(signe=np.sign(r),fort=(y>=15).astype(float),faible=(y<=.3).astype(float),biais=r))
for label,g in dict(km=neg&~miss,sans=neg&miss).items():
    O['appariement'][label]=compare(g&(A<-.2),g&(abs(A)<=.2),[pr,old,t.service_history.fillna('?')],
        dict(fort=(y>=15).astype(float),faible=(y<=.3).astype(float),signe=np.sign(err)))
O['oracle_translation']={}
for label,keys in dict(entretien=[t.service_history.fillna('?')],masse=[np.digitize(low,[.35,.65])],
                       conjoint=[t.service_history.fillna('?'),np.digitize(low,[.35,.65])]).items():
    loss=0.
    groups=[pd.Series(k)[neg] for k in keys]
    for idx in t.loc[neg].groupby(groups[0] if len(groups)==1 else groups).groups.values():
        ordered=np.sort(r[idx])
        half=len(idx)//2
        loss+=ordered[len(idx)-half:].sum()-ordered[:half].sum()
    O['oracle_translation'][label]=(e[neg].sum()-loss)/n
O['unites']={}
for name,data in [('train',t),('test',u)]:
    price=data.price_mad.where(data.price_mad>=1000,data.price_mad*1000)
    O['unites'][name]=dict(prix=sum(data.price_mad<1000),moteur=sum(data.engine_l>10),
        mediane_prix=price.median(),multiples_500=sum(np.isclose(price%500,0)))
O['segments']['neg_sans']=stats(neg&miss)
O['segments']['neg_km']=stats(neg&~miss)
assert abs(sum(v['part'] for k,v in O['segments'].items() if k.startswith(('pro_','part_')))-1)<1e-10
assert O['bornes']['P31_S8+P22+P29M+P29T+Cat']['plafonds']['global']>=e.mean()-O['modeles']['P31']['mae']
O['P34_instantane']={}
extra={k:np.full(n,np.nan) for k in ('tech','coh','joint','aux','blend_joint','price_gap_base','price_gap_enriched')}
for j in range(1,6):
    z=archive(f'campagne_p34/fold_{j}')
    ids=z['idx']
    assert np.array_equal(ids,np.flatnonzero(f==j)) and np.array_equal(z['s9'],p[ids])
    for k in extra:
        extra[k][ids]=z[k]
        assert np.isfinite(z[k]).all()
    for k in ('tech','coh','joint','aux'):
        assert max(abs(z[k]-p[ids]-.375*(z['a_'+k]-z['a_base'])))<1e-10
    O['P34_instantane'][str(j)]=dict(
        mae={k:abs(y[ids]-z[k]).mean() for k in ['s9','tech','coh','joint','aux','blend_joint']},
        log_prix={k:abs(z['price_gap_'+k]).mean() for k in ['base','enriched']})
for label,g in dict(km=neg&~miss,sans=neg&miss).items():
    O['appariement'][label+'_annee']=compare(g&(A<-.2),g&(abs(A)<=.2),[pr,t.reg_year],
        dict(fort=(y>=15).astype(float),faible=(y<=.3).astype(float),signe=np.sign(err)))
O['P34']={}
for k,h in extra.items():
    if k.startswith('price_gap'):
        O['P34'][k]={label:abs(h[m]).mean() for label,m in dict(tous=neg|~neg,km=neg&~miss,sans=neg&miss).items()}
        continue
    gains=e-abs(y-h)
    O['P34'][k]=dict(mae=abs(y-h).mean(),gain=gains.mean(),
        par_pli=[gains[f==j].mean() for j in range(1,6)],
        appui_P31=(e-np.sign(y-models['P31'])*(y-h)).mean())
for label,g in dict(km=neg&~miss,sans=neg&miss).items():
    gap=extra['price_gap_base']
    O['appariement'][label+'_D']=compare(g&(gap<-.2),g&(abs(gap)<=.2),[pr,t.reg_year],
        dict(fort=(y>=15).astype(float),faible=(y<=.3).astype(float),signe=np.sign(r)))
save()

