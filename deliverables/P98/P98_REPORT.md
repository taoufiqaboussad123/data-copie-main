# P98 — Experts du risque conditionnel, kilométrage latent et structure des remises

## Résultats exécutés

La soumission P96 a obtenu 2.72441 sur le leaderboard public (7e place, capture fournie par l'utilisateur) ; le score public de P97 n'est pas connu. Les valeurs suivantes sont les MAE OOF sur deux partitions historiques de cinq plis de 5 000 annonces, pas des scores Kaggle.

| Modèle | Seed 84471613 | Seed 84471614 | MAE moyenne | Gain vs P97 | Plis gagnés vs P97 |
|---|---:|---:|---:|---:|---:|
| T4 | 2.944805 | 2.954446 | 2.949625 | -0.224122 | 0/10 |
| P96 | 2.720162 | 2.749777 | 2.734970 | -0.009466 | 2/10 |
| P97 | 2.710195 | 2.740813 | 2.725504 | — | — |
| P98 résiduel seul | 2.702236 | 2.735762 | 2.718999 | 0.006505 | 10/10 |
| P98 transfert seul | 2.705616 | 2.737761 | 2.721689 | 0.003815 | 10/10 |
| **P98 retenu** | **2.692204** | **2.728431** | **2.710318** | **0.015186** | **10/10** |
| P98 agressif exploratoire | 2.685961 | 2.729240 | 2.707601 | 0.017903 | 8/10 |

Gain P98 vs P96 : 0.024652 (0.90%). IC95 bootstrap apparié vendeur sur les gains moyens par annonce des deux seeds, 5 000 tirages : [0.005494 ; 0.025994] vs P97. L'agressif descend un peu plus mais présente un intervalle plus large [0.002109 ; 0.035436] et deux plis perdants. Retenu : P98 à 10/10, pas la variante agressive. Ce n'est pas un saut de 0.10 ; le score 2.32 du leader demeure loin.

## Données et hypothèses

Les 5 000 cibles sont des remises, non des prix de vente. La distribution présente une masse à zéro et une masse à 0.3 (ne pas imposer une loi continue unique). Chez les particuliers flexibles avec véhicules de 10 à 15 ans, la médiane observée est 10 avec kilométrage connu, 14 en son absence. Ceci motive une modélisation conditionnelle de la non-réponse, mais ne prouve pas un mécanisme causal. Le segment particulièrement difficile comporte 410 particuliers flexibles sans kilométrage.

## Expériences (exécutées)

1. Transfert contrefactuel : estimation de quantiles du kilométrage à partir des caractéristiques du véhicule, et quantiles conditionnels au prix ; vraisemblance de prix hédonique monotone en km et pondération des valeurs contrefactuelles ; distributions de remise via donneurs renseignés, modèle global sans km, modèle dédié aux manquants. 55 blocs de features (50 validation et 5 test) construits en références seules. La calibration ordinale HGB réduite à 25% sur les particuliers flexibles manquants gagne 10/10, MAE 2.721689. Ne pas remplacer par une seule imputation médiane.
2. Mélange censuré de une ou deux composantes normales transformées (identité, asinh, log1p) et zéro structurel : hypothèse de censure à 0.35 correspondant à la masse à 0.3. Pas de gain global robuste. Un expert censuré log à une composante est utile pour prix fermes mais a été supplanté dans la combinaison retenue par le nouveau modèle des masses.
3. Géographie : densités de classe GMM privées flexibles (coordonnées, âge, prix et km absent), KDE locales conditionnelles à plusieurs rayons et profils, exclusion du vendeur courant dans les voisinages, RBF spatiales pénalisées par ville. 55 blocs. Calibration ordinale P98 avec profils économiques + géographie, modèle de masses 0 et 0.3 avec composante conditionnelle positive pour les particuliers flexibles, puis queue lognormale. Les modèles globaux seuls n'apportent pas de saut ; les experts de régimes sont utiles.
4. Correction résiduelle ordinale HGB : apprend la CDF de (y - proxy_P97) / échelle de la queue positive. Sur les annonces externes, remplace le proxy par la vraie prédiction P97, et inverse la CDF au niveau 0.5. La variante retenue, proxy_tail_ord_1.0, utilisée à 25%, gagne 10/10. Les variantes LAD régularisées et mises à l'échelle relative sont testées, non retenues.
5. Traitement des atomes : pour prix négociables, ramène les prédictions dans ]0.3, 1.25] à 0.3. Seuil choisi après inspection des OOF, donc exploratoire, pas une règle révélée certaine du DGP.

## Règle finale fixe

Soit p = P97, r = médiane corrigée du résidu, t = expert ordinal geo-économique avec le transfert kilométrage, f = expert des masses et queue de remise géographique. Le modèle est une mixture of experts à routage fixe, pas un arbre dont la profondeur est ajustée.

* Prix ferme : 0.60*p + 0.25*r + 0.15*f.
* Prix négociable, particulier, absence de km : 0.50*p + 0.25*r + 0.25*t.
* Autres prix négociables : 0.75*p + 0.25*r.
* Si prix négociable et 0.3 < prédiction <= 1.25, ramener à 0.3.
* L'agressif remplace le poids de f par 0.40 (et celui de p par 0.35) sur prix ferme seulement.

Le gain est le plus élevé sur les 410 annonces privées négociables à kilométrage absent : MAE 5.226757 -> 5.158392, soit 0.068365. Prix fermes : 1.901438 -> 1.886612 ; particuliers négociables avec km : 2.514339 -> 2.502741 ; dealers négociables : 2.990221 -> 2.985054. Données : P98_segments.csv.

## Limites importantes

Les experts P98 n'utilisent pas n_messages ou les identifiants comme prédicteurs. seller_id n'est employé que pour les groupes, exclusions et bootstrap. Les cibles externes de chaque pli ne sont pas fournies aux ajustements P98. Les deux seeds partagent les 5 000 cibles ; les plis externes historiques ne sont pas entièrement disjoints par vendeur. Les features P95/P96 et le proxy P97 sont hérités du protocole historique ; dans le proxy interne P97 v2, les features d'une ligne peuvent tenir compte des labels de l'autre bloc interne retenu, donc ne pas prétendre à un crossfit totalement imbriqué. Le bootstrap mesure l'incertitude conditionnelle, pas celle de sélection : ces variantes, poids et seuils ont été choisis sur les mêmes OOF. Confirmation indépendante nécessaire. T4 n'est pas reconstruit, les CDF historiques P22 ne sont pas restaurées. Aucune garantie du leaderboard privé ni de gain public. Aucun accès / aucune soumission Kaggle effectué.

## Candidats test

Ce sont des prédictions test sur 3 000 annonces, apprentissage sur 5 000 références par crossfit des profils, différent du régime 4 000/1 000 externe en validation. Les IDs sont identiques à sample_submission.csv et dans le même ordre ; format id,discount, valeurs finies entre 0 et 100. Le P98 retenu change 2 271 prédictions vs P97, déplacement absolu moyen 0.215272, min 0, max 30.668658. SHA256 : 63dadaeb14de36cd70d8c0cf8475600cfac2601e937b8f2f9f61ce099cac640b. Variante agressive aussi fournie à titre exploratoire, pas recommandée pour la première soumission.

## Étape P99 : chercher un changement de MAE plus important

Ne pas optimiser mécaniquement les poids sur les mêmes OOF. Chercher une rupture sur le problème d'identifiabilité du régime de négociation : valider sur des groupes de vendeurs indépendants, reconstituer des distributions conditionnelles avec masses exactes et queue positive, modéliser les variables observables qui distinguent les annonces à 0.3 des annonces à remise élevée, particulièrement sur km absent. Quantifier le plafond d'un oracle par régime (diagnostic uniquement, jamais prédicteur), puis tester une gate de risque sur vrais folds imbriqués uniquement si les experts distincts montrent une complémentarité substantielle. Priorité au gain robuste plutôt qu'à un ajustement de seuil additionnel.

## Reproductibilité

Le replay de la règle retenue a réentraîné ses trois experts sur le premier pli de la seed 84471613 : écart absolu maximal 3.55e-15 pour chacun des trois experts par rapport aux fichiers expérimentaux. Ceci confirme la parité du replay pour ce pli uniquement (pas la reconstruction de T4 ni l'intégralité des dix plis). Tous les fichiers OOF et test ont été alignés aux identifiants. Logs dans le ZIP.
