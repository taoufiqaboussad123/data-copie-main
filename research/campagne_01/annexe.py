"""Produit des tableaux lisibles à partir des sorties de bilan.py, sans entraînement."""
from pathlib import Path
import pandas as pd
import numpy as np
import hashlib,json
D=Path(__file__).resolve().parent
out=D/'bilan'
def read(name): return pd.read_csv(out/(name+'.csv'))
scores=read('scores')
details=read('segments_plis')
aux=read('auxiliaires')
checks=read('reproduction')
pairs=read('comparaisons')
diag=read('calibration')
timing=read('temps_reels')
assert len(checks)==9 and checks.ecart.abs().max()<1e-8 and checks.ecart_pli_max.max()<=.000051
assert len(timing)==140 and timing.groupby(['calcul','protocole']).size().eq(5).all()
assert len(scores)==60 and scores.groupby('protocole').size().eq(15).all()
assert np.isfinite(scores.select_dtypes('number')).all().all()
assert (details[details.segment=='ensemble'].query('pli==0').n==5000).all()
assert (details.query("segment=='ensemble' and pli>0").groupby(['modele','protocole']).n.sum()==5000).all()
names={'decote_affiche':'Décote Ridge affiché','decote_net':'Décote Ridge net','base':'Marché brut','historique':'Correction historique','strict':'Référence stricte','prix':'Prix normalisé','moteur':'Cylindrée normalisée','deux':'Deux unités',
       'direct':'Net direct','tx_base':'Net sans correction','transaction':'Net avec correction','distribution':'Médiane par seuils','exceptions':'Exceptions fermes',
       'physique':'Deux unités + affiché physique','net_normalise':'Deux unités + net physique'}
def table(df,labels,digits=4):
    lines=['| '+' | '.join(labels)+' |','|---'+'|---:'*(len(labels)-1)+'|']
    for row in df.itertuples(index=False,name=None):
        cells=[]
        for x in row:
            if isinstance(x,float): s=f'{x:.{digits}f}'.replace('.',',')
            else: s=str(names.get(x,x))
            cells.append(s)
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)
lines=['# P0–P2 · Tableaux de validation','MAE en points de remise. Un gain positif correspond à une baisse de MAE par rapport à la référence stricte du même protocole. Durées en secondes sur cette machine pour les cinq plis, avec réutilisation de calculs et concurrence entre processus. Les intervalles à 95 % sont conditionnels aux prédictions obtenues. Ils ne corrigent pas la sélection multiple.',
       'Les tableaux détaillés au format CSV donnent les valeurs à dix décimales. Le pli 0 agrège les cinq plis en pondérant chaque ligne également. Les segments se recoupent.']
for p,title in [('hybride','Hybride'),('42','KFold 42'),('2025','KFold 2025'),('seller','Vendeurs séparés')]:
    s=scores[scores.protocole==p].copy()
    s['temps']=s.secondes.round().astype(int)
    lines+=['## '+title,'### MAE et temps de calcul',
        table(s[['modele','pli1','pli2','pli3','pli4','pli5','mae','gain','ic_bas','ic_haut','temps']],['Recette','P1','P2','P3','P4','P5','MAE','Gain','IC bas','IC haut','s'],5)]
    d=details[(details.protocole==p)&(details.pli==0)].pivot(index='modele',columns='segment',values='mae').loc[s.modele]
    lines+=['### MAE par segment','Les colonnes par type de vendeur, ancienneté et kilométrage concernent les prix négociables. Les deux dernières colonnes portent sur tous les prix.',
        table(d[['ferme','negociable','neg_pro','neg_particulier','neg_ancien','neg_km_absent','neg_km_present','petit_prix','cylindree_cc']].reset_index(),
              ['Recette','Ferme','Négociable','Pro','Particulier','≤ 2011','Km absents','Km connus','Prix atypique','Cyl. atypique'])]
    a=aux[(aux.protocole==p)&(aux.pli==0)&(aux.segment=='ensemble')]
    lines+=['### Estimation auxiliaire','Erreur absolue moyenne sur log(1 + prix), en MAD et en pourcentage du prix affiché normalisé. Les cibles nettes et affichées diffèrent.',
        table(a[['modele','cible','mae_log','mae_mad','erreur_pct_prix_affiche']],['Recette','Cible','Log','MAD','% du prix'])]
    b=pairs[pairs.protocole==p]
    lines+=['### Différences appariées entre variantes',table(b[['temoin','candidat','gain','ic_bas','ic_haut','plis_gagnes']],
            ['Témoin','Candidat','Gain','IC bas','IC haut','Plis gagnés'],5)]
    c=diag[(diag.protocole==p)&(diag.pli==0)&diag.segment.isin(['ferme','negociable'])]
    lines+=['### Probabilités et calibration',table(c[['segment','evenement','taux','predit','brier','max_proba','depasse_50','vrais_positifs']],
            ['Segment','Événement','Observé','Prédit','Brier','Maximum','Préd. > 50 %','Vrais positifs'])]
(out/'TABLEAUX.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
files=[*D.glob('*.py'),*D.glob('*.npz'),*D.glob('*.csv'),*out.glob('*.csv'),out/'TABLEAUX.md']
(out/'empreintes.json').write_text(json.dumps({f.relative_to(D).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
print('Validations OK',len(scores),len(details),len(timing),len(files))
