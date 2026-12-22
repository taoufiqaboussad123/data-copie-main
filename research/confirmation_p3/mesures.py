"""Évaluation appariée. Le gain groupé est calculé sur la moyenne des pertes par ligne."""
from .confirmer import D,C,seeds,splits,val,np,pd,json,hashes,versions,verify
t=val.T
y=val.Y
firm=t.price_firm.eq(1).to_numpy()
pro=t.seller_type.eq('dealer').to_numpy()
old=t.reg_year.le(2011).to_numpy()
miss=t.km.isna().to_numpy()
small=t.price_mad.lt(1000).to_numpy()
cc=t.engine_l.gt(10).to_numpy()
allrows=np.ones(len(t),bool)
segments={'ensemble':allrows,'negociable':~firm,'ferme':firm,'ferme_pro':firm&pro,'ferme_particulier':firm&~pro,
    'neg_pro':~firm&pro,'neg_particulier':~firm&~pro,'neg_ancien':~firm&old,'neg_recent':~firm&~old,
    'neg_km_absent':~firm&miss,'neg_km_present':~firm&~miss,'ancien_absent':~firm&old&miss,
    'ancien_absent_pro':~firm&old&miss&pro,'ancien_absent_particulier':~firm&old&miss&~pro,
    'ancien_present':~firm&old&~miss,'recent_absent':~firm&~old&miss,'recent_present':~firm&~old&~miss,
    'prix_atypique':small,'cylindree_atypique':cc,'standard':~(small|cc),
    'neg_zero':~firm&(y==0),'neg_03':~firm&(y==.3),'neg_sup03':~firm&(y>.3)}
def interval(m,loss):
    # Rééchantillonnage par vendeur dans chaque strate du segment, mêmes tirages pour les deux modèles.
    rng=np.random.default_rng(91)
    total=np.zeros((2000,3))
    for kind in (pro,~pro):
        sub=m&kind
        if not sub.any(): continue
        codes=pd.factorize(t.seller_id[sub])[0]
        stats=np.column_stack([np.bincount(codes),np.bincount(codes,weights=loss[sub,0]),np.bincount(codes,weights=loss[sub,1])])
        for j in range(0,2000,100):
            draw=rng.integers(len(stats),size=(100,len(stats)))
            total[j:j+100]+=stats[draw].sum(axis=1)
    means=total[:,1:]/total[:,:1]
    return np.quantile(np.column_stack([means,means[:,0]-means[:,1]]),[.025,.975],axis=0)
def summarize(label,fold,seg,m,loss):
    a,b=loss[m].mean(axis=0)
    row=dict(partition=label,pli=fold,segment=seg,n=int(m.sum()),vendeurs=int(t.seller_id[m].nunique()),
             stricte=a,decote_net=b,gain=a-b)
    low,high=interval(m,loss)
    for k,l,h in zip(['stricte','net','gain'],low,high):
        row[k+'_bas']=l
        row[k+'_haut']=h
    return row
rows=[];times=[];losses=[]
for seed in seeds:
    pred=np.full((len(t),2),np.nan)
    for j,(i,v) in enumerate(splits(seed),1):
        with np.load(D/f'oof_{seed}_{j}.npz') as z:
            assert np.array_equal(v,z['idx']) and np.isnan(pred[v]).all()
            pred[v]=np.column_stack([z['strict'],z['decote_net']])
            times.append(dict(seed=seed,pli=j,**{k:float(z[k]) for k in ['sec_ref','sec_net','elapsed']}))
    assert np.isfinite(pred).all() and (pred[firm]==0).all()
    loss=abs(pred-y[:,None])
    losses.append(loss)
    for j,(i,v) in enumerate(splits(seed),1):
        mask=np.zeros(len(t),bool)
        mask[v]=True
        for seg,m in segments.items():
            if (mask&m).any(): rows.append(summarize(seed,j,seg,mask&m,loss))
    for seg,m in segments.items(): rows.append(summarize(seed,0,seg,m,loss))
for seg,m in segments.items(): rows.append(summarize('moyenne',0,seg,m,np.mean(losses,axis=0)))
r=pd.DataFrame(rows)
r.to_csv(D/'mesures.csv',index=False,float_format='%.10f')
pd.DataFrame(times).to_csv(D/'durees.csv',index=False)
r=r[(r.pli==0)|(r.segment=='ensemble')]
r.to_csv(D/'synthese.csv',index=False,float_format='%.10f')
print(r[r.segment=='ensemble'].round(6).to_string(index=False))
# Contrôle de stabilité sur les seules prédictions déjà archivées en P2.
p2=[]
for p in ['hybride','42','2025','seller']:
    o=np.full(len(t),np.nan)
    for j in range(1,6):
        f=C/f'decote_{p}_{j}.npz'
        from .confirmer import sha
        assert sha(f)==json.loads((C/'bilan/empreintes.json').read_text())[f.name]
        with np.load(f) as z: o[z['idx']]=z['decote_net']
    assert np.isfinite(o).all()
    p2.append(o)
m=segments['ancien_absent']
f=t.assign(perte=np.abs(np.array(p2)-y).mean(axis=0),faible=y<=.3,forte=y>=15)[m]
res=[]
for field,group in [('vendeur',f.seller_type),('version_absente',f.version.isna()),('annee',f.reg_year)]:
    for k,a in f.groupby(group):
        res.append(dict(critere=field,groupe=k,n=len(a),mae=a.perte.mean(),mediane=a.discount.median(),faible=a.faible.mean(),forte=a.forte.mean()))
pd.DataFrame(res).to_csv(D/'diagnostic_P2.csv',index=False)
assert verify()[0]==hashes
(D/'audit.json').write_text(json.dumps(dict(versions=versions,sha256=hashes,partitions=seeds,
    controles=['identité des sources et de train.csv','disjonction des indices externes et internes',
               'couverture unique par partition','cibles de validation masquées pour les dix plis',
               'aucune prédiction manquante','prédiction nulle des prix fermes'],
    replay=[json.loads((D/f'replay_{s}.json').read_text()) for s in seeds]),indent=2,ensure_ascii=False),encoding='utf8')
