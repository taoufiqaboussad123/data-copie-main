"""Document S11 feature roles and descriptive diagnostics, without fitting."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def main():
    stats=pd.read_csv(OUT/'columns.csv')
    roles={}
    def put(cols,role,reason):
        for c in cols.split(): roles[c]=(role,reason)
    put('id','Exclu des prédicteurs','Identifiant de ligne, réservé à l’alignement.')
    put('discount','Cible','Réponse en pourcentage, utilisée uniquement pour apprendre et évaluer.')
    put('n_messages','Exclu','Absent du test selon les statistiques des CSV, risque de fuite.')
    put('make model','Catégories brutes et valorisation Ridge','Identité du véhicule et partage marque–modèle.')
    put('version','Catégorie brute','One-hot HGB avec seuil 10, catégorie native LightGBM. Pas de fragments dans S11.')
    put('reg_year','Brut, âge et interactions Ridge','Ancienneté et courbe temporelle de valorisation.')
    put('km','Brut, log, par âge et interactions Ridge','Usage et absence explicite dans la valorisation.')
    put('engine_l','Normalisé, brut et Ridge','Valeurs supérieures à 10 divisées par 1 000 avant calculs.')
    put('fiscal_power','Brut, ratios et Ridge','Puissance fiscale et information technique.')
    put('gearbox fuel body_type seats doors origin first_owner service_history',
        'Brut et Ridge','Caractéristiques du véhicule utilisées dans la valorisation.')
    put('color','Brut','Catégorie véhicule dans les modèles directs et de prix.')
    put('price_mad','Normalisé, original, log, ratios et écarts de prix','Valeur inférieure à 1 000 multipliée par 1 000 dans la normalisation historique.')
    put('price_firm','Brut, segmentation et interactions P22','S8 impose zéro aux prix fermes, P22 partagé peut produire une remise positive.')
    put('city lat lon','Brut et voisinage géographique','Ville et coordonnées servent aussi à la correction P45.')
    put('post_month ad_weekday ad_hour','Numérique brut','Information temporelle disponible, sans transformation cyclique explicite dans S11.')
    put('seller_type','Catégorie et interactions P22','Distinction dealer/private et interactions photos–prix ferme.')
    put('seller_id','Catégorie et filtre géographique','Identité vendeur et exclusion des voisins du même vendeur.')
    put('seller_n_ads seller_since_months phone_verified','Brut, transformations du modèle de prix si applicable',
        'Informations sur le vendeur disponibles à la prédiction.')
    put('n_photos','Brut et interactions P22','Nombre de photos croisé avec type de vendeur et price_firm.')
    put('title_length desc_length','Brut, transformations du modèle de prix si applicable','Longueurs disponibles, sans texte intégral.')
    put(' '.join(c for c in stats.column if c.startswith('opt_')),'Indicateur brut','Équipement binaire disponible dans les modèles directs et de prix.')
    assert set(stats.column)==set(roles),set(stats.column)^set(roles)
    stats['role_s11']=stats.column.map(lambda c:roles[c][0]); stats['justification']=stats.column.map(lambda c:roles[c][1])
    stats.to_csv(OUT/'dictionnaire_s11.csv',index=False)
    d=pd.read_csv(ROOT/'data/train.csv'); top=pd.read_csv(OUT/'top50_train.csv')
    firm=d[d.price_firm.eq(1)]; versions=d.version.value_counts()
    stats2={'firm_n':len(firm),'firm_zero':int(firm.discount.eq(0).sum()),
        'firm_positive':int(firm.discount.gt(0).sum()),'firm_above_03':int(firm.discount.gt(.3).sum()),
        'firm_positive_median':float(firm.loc[firm.discount.gt(0),'discount'].median()),
        'top50_firm':int(top.price_firm.eq(1).sum()),'top50_prediction_zero':int(top.prediction.eq(0).sum()),
        'version_nonmissing':int(d.version.notna().sum()),'version_unique':int(len(versions)),
        'version_max_frequency':int(versions.max()),
        'version_rows_frequency_below_10':int(versions[versions<10].sum()),
        'top50_mae_contribution':float(top.abs_error.sum()/len(d))}
    (OUT/'supplement.json').write_text(json.dumps(stats2,indent=2),encoding='utf8')
    print(json.dumps(stats2,indent=2))

if __name__=='__main__': main()
