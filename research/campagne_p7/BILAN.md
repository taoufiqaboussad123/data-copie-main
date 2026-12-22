# P7 — densité des comparables, modèles locaux et géographie

## Décision

La campagne initiale n’a pas produit de gain assez stable pour remplacer `decote_net`. La meilleure comparaison appariée de densité gagne **0,01704 point** en moyenne sur deux plis, sous le seuil pratique de 0,02 et avec un signe différent entre les plis. La médiane locale fait nettement moins bien. Les coordonnées n’apportent presque aucune association résiduelle mesurable après contrôle du score de référence et des principaux régimes. **Conserver la référence Kaggle et arrêter ces trois pistes à ce stade; aucune confirmation sur 8173/9029 n’est justifiée.**

## 1. Rareté et densité du marché

### Objectif et méthode

Mesurer si le nombre de comparables et leur distance donnent une information de difficulté qui n’est pas déjà contenue dans `decote_net` et son estimation de prix de marché.

Les prédictions OOF archivées des protocoles 42 et 2025 ont été réutilisées. Pour chaque observation évaluée, les voisins sont cherchés uniquement dans les prédicteurs du pli d’apprentissage correspondant. Les remises des observations évaluées ne participent jamais au calcul des voisinages. Les comptes distinguent marque/modèle, âge à ±2 ans, prix affiché à ±25 % et kilométrage comparable (km observés à un facteur 2 ou même statut manquant). La distance est une distance à échelles fixées à l’avance entre âge, log-prix, log-km et discordances de marque/modèle/ville; elle n’est pas ajustée sur les cibles.

Pour séparer l’association brute du signal additionnel, une corrélation de rang partielle relie chaque mesure de support à l’erreur absolue OOF, en contrôlant la prédiction de `decote_net`, l’écart logarithmique au prix net attendu, l’âge, l’absence de km et `price_firm`. Cette statistique est descriptive, pas une preuve de causalité ni une mesure de gain de modèle.

### Résultats observés

- Sur les protocoles 42 et 2025, les annonces dans le quartile le moins soutenu ont une MAE moyenne d’environ **4,31** et **4,17**, contre **2,33** et **2,42** dans le quartile le plus soutenu. La médiane du nombre de comparables stricts est respectivement 0 et 7.
- Cette association brute s’atténue nettement après les contrôles. Pour `n_model_age2_price25_km2x`, la corrélation partielle avec l’erreur absolue vaut **−0,0239** sur 42 et **−0,0132** sur 2025. Pour le nombre de voisins dans un rayon de distance ≤3, elle vaut **−0,0076** et **−0,0021**. La distance médiane aux cinq plus proches a une corrélation partielle de **+0,0186** et **+0,0102**.
- L’essentiel de la forte relation brute semble donc déjà reflété par la prédiction du modèle, l’écart au prix attendu, l’âge ou l’absence de kilométrage. Il subsiste au plus un signal faible et instable.

### Intégration dans `decote_net`

Les indicateurs `log1p(nombre de comparables stricts)` et distance médiane aux cinq plus proches ont été ajoutés à l’HGB et au correcteur de médiane des résidus. Les mesures attachées aux lignes d’apprentissage sont calculées en leave-one-out; celles des lignes évaluées utilisent uniquement les lignes d’apprentissage. La construction des prix auxiliaires et la correction des résidus restent imbriquées dans le pli externe. Le comparateur `decote_net` gelé et le candidat utilisent les mêmes deux plis aléatoires, graine **537031**.

| Pli | `decote_net` | Avec densité | Gain (référence − candidat) |
|---:|---:|---:|---:|
| 1 | 3,13984 | 3,15031 | −0,01048 |
| 2 | 3,00883 | 2,96427 | +0,04456 |
| **Moyenne des deux plis** | **3,07433** | **3,05729** | **+0,01704** |

Un pli perd et l’autre gagne; le gain moyen est inférieur au seuil pratique retenu. Il ne justifie ni une validation complète ni une confirmation réservée. Il faut interpréter les lignes par pli comme l’écran initial, pas comme une MAE locale confirmée comparable aux 3,20607 de référence P3.

## 2. Médiane locale à distance adaptative

### Méthode

Une médiane pondérée directe des remises des voisins a été évaluée avec un rayon adaptatif défini par le 20e ou le 50e voisin. Les distances et les remises des voisins proviennent uniquement du pli d’apprentissage. L’évaluation reprend exactement les plis 1 et 2 de la graine 537031 utilisés pour le comparateur `decote_net`.

### Résultats

| Pli | `decote_net` | Médiane locale k=20 | Médiane locale k=50 | Mélange fixe 25 % k=50 |
|---:|---:|---:|---:|---:|
| 1 | 3,13984 | 5,03510 | 4,79290 | 3,36972 |
| 2 | 3,00883 | 4,74200 | 4,50090 | 3,17569 |

Les deux variantes locales perdent nettement sur les deux plis; même un mélange fixe modeste dégrade la MAE. Les voisines partagent des caractéristiques de véhicule, mais pas suffisamment le processus de négociation. Cette piste est arrêtée. Cela confirme aussi que la difficulté des annonces rares ne se résout pas en prenant simplement la médiane des annonces proches.

## 3. Effets géographiques variables

### Méthode et résultats

Un diagnostic OOF a comparé les erreurs par ville et mesuré une association partielle des coordonnées avec l’erreur absolue, en contrôlant la prédiction, l’âge, le statut de km, le prix ferme et le type de vendeur. Sur les deux plis P7 réunis, les corrélations partielles de rang entre latitude/longitude et erreur absolue sont **−0,0159** et **−0,0236**. Les médianes des résidus signés par ville sont toutes nulles dans cet échantillon; nous ne traitons donc pas le résidu moyen positif global comme une correction à appliquer.

La MAE varie entre villes — environ 2,00 à Meknès et 4,84 à Fès sur cet écran — mais les effectifs de certaines villes sont modestes, et la référence utilise déjà la ville et les coordonnées. Ces écarts ne démontrent pas un effet géographique additionnel. Aucun modèle à coefficients spatiaux variables n’a été entraîné.

## Protocole, coût et intégrité

- Écran principal : deux plis externes de même graine **537031**, 1 000 observations chacun; référence et candidat sont appariés.
- La transformation de prix et les prédictions du prix net sont estimées uniquement dans les sous-ensembles d’apprentissage; la génération des résidus de correction est imbriquée. Aucun `n_messages` n’est utilisé.
- Les partitions **8173 et 9029** n’ont pas été consultées. Aucun modèle préentraîné, jeu externe ou enrichissement externe n’a été utilisé.
- L’intégration isolée a pris environ **85 secondes** de calcul modèle (38,5 s pour les deux références et 46,1 s pour les candidats). Les diagnostics de support et de médiane locale ont pris environ 20 secondes. Un premier brouillon non isolé, ensuite exclu, a consommé 85 secondes supplémentaires. Le calcul mesuré total est donc d’environ **3 min 10 s**, bien sous la limite de 15 minutes.
- Un premier brouillon d’intégration avait aussi ajouté `marge_aux` au correcteur, en plus des variables de densité. Il a été conservé sous `density_integration_nonisolated_aux_*`, puis exclu de la conclusion. Les résultats définitifs ci-dessus proviennent de l’ablation propre où seuls les indicateurs de support ont été ajoutés.
- Aucun fichier de modèle ou de soumission n’a été modifié. Les empreintes SHA-256 du modèle et du CSV restent celles du manifeste de la cinquième soumission : `17f382e3e94cf3e7ccdb833074d71cea2077a5392b2da8821b951e827444a4b8` et `eb1240c1773aa6be554380bf872b6bad19db96cfab9d8fba3d8577303c2bbd92`.
- Aucune soumission Kaggle, aucun commit ni push n’a été effectué.

## Conclusion

Le support local prédit la difficulté de façon marginale, mais apporte peu d’information conditionnelle supplémentaire à `decote_net`. Les indicateurs de densité donnent un petit gain non robuste; la régression locale est nettement moins performante; les données ne soutiennent pas une nouvelle correction géographique à ce stade. La recommandation est de **conserver `decote_net` comme référence**, archiver ces trois résultats négatifs/non concluants, et ne pas utiliser 8173/9029 pour confirmer ces variantes.

## Artefacts reproductibles

- `market_support.py` et les tableaux `market_support_oof.csv`, `market_support_error_association.csv`, `market_support_error_quartiles.csv`.
- `density_integration.py`, `density_integration_screen.csv`, `density_integration_predictions.npz`, `density_integration_screen.json`.
- `local_geo_screen.py`, `local_median_summary.csv`, `local_median_oof.csv`, `geographic_oof_screen.csv`.
- Résultats du brouillon non isolé : `density_integration_nonisolated_aux_screen.csv` et fichiers associés.
