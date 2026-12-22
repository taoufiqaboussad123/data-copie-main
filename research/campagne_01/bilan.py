"""Consolide les plis terminés sans ajuster de modèle. Gains positifs = meilleure MAE."""
from .validation import T,Y,D,protocols,partitions,normalized,pd,np,ROOT,json
import hashlib
from .distribution import levels
out=D/'bilan'
out.mkdir(exist_ok=True)
prix=normalized(T,'prix').price_mad.to_numpy()
firm=T.price_firm.eq(1).to_numpy()
pro=T.seller_type.eq('dealer').to_numpy()
missing=T.km.isna().to_numpy()
old=T.reg_year.le(2011).to_numpy()
small=T.price_mad.lt(1000).to_numpy()
cc=T.engine_l.gt(10).to_numpy()
def bootstrap(g):
    # Rééchantillonnage en grappes stratifié sur le type du vendeur.
    gen=np.random.default_rng(91)
    sums=np.zeros(2000)
    counts=np.zeros(2000)
    for m in (pro,~pro):
        codes=pd.factorize(T.seller_id[m])[0]
        s=np.bincount(codes,weights=g[m])
        n=np.bincount(codes)
        for j in range(0,2000,100):
            ids=gen.integers(len(n),size=(100,len(n)))
            sums[j:j+100]+=s[ids].sum(1)
            counts[j:j+100]+=n[ids].sum(1)
    return np.quantile(sums/counts,[.025,.975])

def read(mode,p,j):
    path=D/f'{mode}_{p}_{j}.npz'
    if not path.exists(): return None
    with np.load(path) as z: return dict(z)

scores=[]; details=[]; aux=[]; diagnostics=[]; checks=[]; timing=[]; pairs=[]
for p in protocols:
    splits=partitions(p)
    folds=np.zeros(len(T),int)
    known=np.zeros(len(T),bool)
    near=np.zeros(len(T),bool)
    for j,(i,v) in enumerate(splits,1):
        folds[v]=j
        known[v]=T.seller_id.iloc[v].isin(T.seller_id.iloc[i]).to_numpy()
        key=T.make+'|'+T.model
        near[v]=key.iloc[v].isin(key.iloc[i[small[i]]]).to_numpy()
    masks={'ensemble':folds>0,'negociable':~firm,'ferme':firm,'neg_pro':~firm&pro,
           'neg_particulier':~firm&~pro,'ferme_pro':firm&pro,'ferme_particulier':firm&~pro,
           'pro_connu':pro&known,'pro_inconnu':pro&~known,'particulier_inconnu':~pro&~known,
           'neg_km_absent':~firm&missing,'neg_km_present':~firm&~missing,
           'neg_ancien':~firm&old,'neg_recent':~firm&~old,'neg_ancien_km_absent':~firm&old&missing,
           'petit_prix':small,'cylindree_cc':cc,'standard':~(small|cc),
           'standard_modele_avec_petit_prix':near&~(small|cc),
           'neg_zero':~firm&(Y==0),'neg_03':~firm&(Y==.3),'neg_sup03':~firm&(Y>.3),
           'ferme_positif':firm&(Y>0),'ferme_zero':firm&(Y==0)}
    preds={}; secs={}; prices={}
    q=np.full((len(T),len(levels)),np.nan)
    prob=np.full(len(T),np.nan)
    def add(name,x,s):
        assert np.isfinite(x).all() and (x>=0).all()
        preds.setdefault(name,np.full(len(T),np.nan))[v]=x
        secs.setdefault(name,{})[j]=float(s)
    for j,(i,v) in enumerate(splits,1):
        ref=read('brut',p,j)
        for mode in ['brut','prix','moteur','deux','p2','temoin','decote']:
            r=read(mode,p,j)
            if r is None: continue
            assert np.array_equal(r['idx'],v)
            timing.append(dict(protocole=p,pli=j,calcul=mode,secondes=float(r['elapsed'])))
            if mode in ('temoin','decote'):
                for key in (('physique','net_normalise') if mode=='temoin' else ('decote_affiche','decote_net')):
                    add(key,r[key],r[key+'_sec'])
                    prices.setdefault(key,np.full(len(T),np.nan))[v]=r[key+'_prix']
            elif mode!='p2':
                prices.setdefault(mode,np.full(len(T),np.nan))[v]=r['aux']
                if mode=='brut':
                    add('base',r['base'],r['shared'])
                    add('historique',r['historique'],r['historique_sec'])
                add('strict' if mode=='brut' else mode,r['strict'],r['strict_sec'])
            else:
                for key in ('direct','tx_base','transaction','distribution'):
                    add(key,r[key],r[key+'_sec'])
                q[v]=r['cdf_values']
                prob[v[firm[v]]]=r['firm_p']
                prices.setdefault('transaction',np.full(len(T),np.nan))[v]=r['net_est']
                if ref is not None:
                    adj=ref['strict'].copy()
                    adj[firm[v]]=r['firm_pred']
                    add('exceptions',adj,ref['strict_sec']+r['firm_sec'])
    if 'strict' not in preds or np.isnan(preds['strict']).any(): continue
    referr=abs(preds['strict']-Y)
    for name,pred in preds.items():
        if np.isnan(pred).any(): continue
        err=np.abs(pred-Y)
        gain=referr-err
        low,high=bootstrap(gain)
        row=dict(protocole=p,modele=name,mae=err.mean(),gain=gain.mean(),ic_bas=low,ic_haut=high,
                 secondes=sum(secs[name].values()))
        for j in range(6):
            selection=folds==j if j else folds>0
            if j: row['pli'+str(j)]=err[selection].mean()
            for seg,mask in masks.items():
                m=selection&mask
                if not m.any(): continue
                details.append(dict(protocole=p,modele=name,pli=j,segment=seg,n=int(m.sum()),mae=err[m].mean(),
                    reference=referr[m].mean(),gain=gain[m].mean(),contribution_gain=gain[m].sum()/selection.sum(),
                    secondes=secs[name][j] if j else row['secondes']))
        scores.append(row)
        if p!='hybride' and name in ['strict','base','historique']:
            k=list(protocols).index(p)
            if name=='base':
                archive=json.loads((ROOT/'models/oof_residual_correction_results_20261213.json').read_text())[k]['models']['base']
            else:
                a=json.loads((ROOT/'models/missingness_local_results_20261213.json').read_text())[ 'protocol_results'][k]['models']
                archive=a['reference_strict_nested_oof_correction' if name=='strict' else 'reference_current_oof_correction']
            checks.append(dict(protocole=p,modele=name,archive=archive['mae'],mesure=err.mean(),
                ecart=err.mean()-archive['mae'],ecart_pli_max=max(abs(row['pli'+str(j)]-archive['fold_mae'][j-1]) for j in range(1,6))))
    for control,arm in [('physique','net_normalise'),('deux','net_normalise'),('deux','physique'),
                        ('decote_affiche','decote_net'),('deux','decote_affiche'),('deux','decote_net'),
                        ('base','tx_base'),('moteur','deux'),('prix','deux')]:
        if control in preds and arm in preds:
            g=abs(preds[control]-Y)-abs(preds[arm]-Y)
            if np.isfinite(g).all():
                low,high=bootstrap(g)
                pairs.append(dict(protocole=p,temoin=control,candidat=arm,gain=g.mean(),
                                  ic_bas=low,ic_haut=high,plis_gagnes=sum(g[folds==j].mean()>0 for j in range(1,6))))
    for mode,pred in prices.items():
        if np.isnan(pred).any(): continue
        is_net=mode in ('transaction','net_normalise','decote_net')
        target=prix*(1-Y/100) if is_net else prix
        assert (pred>0).all()
        for j in range(6):
            for seg,mask in masks.items():
                m=mask&(folds==j if j else folds>0)
                if not m.any(): continue
                aux.append(dict(protocole=p,modele=mode,pli=j,segment=seg,n=m.sum(),
                    cible='net' if is_net else 'affiche_normalise',
                    mae_log=np.abs(np.log1p(pred[m])-np.log1p(target[m])).mean(),
                    mae_mad=np.abs(pred[m]-target[m]).mean(),
                    erreur_pct_prix_affiche=100*(np.abs(pred[m]-target[m])/prix[m]).mean()))
    if np.isfinite(prob[firm]).all():
        assert (np.diff(q,axis=1)>=0).all()
        for j in range(6):
            sel=folds==j if j else folds>0
            for seg,mask in masks.items():
                if seg not in ['negociable','neg_pro','neg_particulier','ferme','ferme_pro','ferme_particulier']: continue
                m=sel&mask
                if not m.any(): continue
                for label,pr,event in ([('positif',prob,Y>0)] if seg.startswith('ferme') else
                    [('zero',q[:,0],Y==0),('jusqua_03',q[:,1],Y<=.3),('exact_03',q[:,1]-q[:,0],Y==.3)]):
                    diagnostics.append(dict(protocole=p,pli=j,segment=seg,evenement=label,n=m.sum(),taux=event[m].mean(),
                       predit=pr[m].mean(),brier=np.mean((pr[m]-event[m])**2),max_proba=pr[m].max(),
                       depasse_50=int((pr[m]>.5).sum()),vrais_positifs=int(((pr[m]>.5)&event[m]).sum())))
for name,rows in [('scores',scores),('segments_plis',details),('auxiliaires',aux),('calibration',diagnostics),('comparaisons',pairs),
                  ('reproduction',checks),('temps_reels',timing)]:
    if rows: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.10f')
if scores: print(pd.DataFrame(scores).round(5).to_string(index=False))
print('Temps cumulé des tâches, en secondes',round(sum(x['secondes'] for x in timing)))
