# P93 — rapport de minimisation de MAE

## Résultat exploratoire sur les partitions P83 déjà utilisées

| Seed | T4 | P92 | P93 | Gain P93 vs P92 |
|---|---:|---:|---:|---:|
| 84471613 | 2,944805 | 2,840836 | 2,784379 | 0,056457 |
| 84471614 | 2,954446 | 2,870054 | 2,806343 | 0,063711 |
| Moyenne | 2,949625 | 2,855445 | 2,795361 | 0,060084 |

P93 gagne sur 10/10 plis. Gain moyen conditionnel bootstrap par vendeur, en moyennant les gains des deux seeds pour chaque annonce: [0,040502 ; 0,080045]. Les seeds partagent les mêmes 5 000 annonces. L'intervalle ne couvre pas la sélection des candidats sur ces mêmes données.

La moyenne des prédictions OOF des deux seeds donne 2,761961 pour P93, contre 2,816276 pour P92 et 2,926948 pour T4. Ce diagnostic d'ensemble n'est pas directement comparable à un résultat par seed ou au classement Kaggle.

## Mécanisme

P93 conserve T4 et les champs de P92. Ajouter:
- références économiques Ridge de prix affiché et prix net reconstruit, régularisées par marque/modèle/version, âge et autres caractéristiques techniques;
- statistiques locales de queue et PIT, sur les seuls particuliers de l'apprentissage externe;
- une approximation monotone de l'inverse CDF de P22 apprise sur les couples (X, PIT historique de sous-pli, Y) des 4 000 lignes du train externe. Le transport direct ne dépasse pas T4 (2,953717 vs 2,949625); ses sorties sont utilisées comme variables auxiliaires, non comme substitut à T4;
- un expert direct HGB appris sur 4 000 lignes avec références économiques et géographiques inner-cross-fittées. Sa MAE seule (3,044712 pour sa médiane distributionnelle) ne justifie pas son remplacement de T4; ses probabilités et quantiles apportent des informations complémentaires.

Une distribution conditionnelle est estimée par cinq modèles: HGB P92, HGB enrichi, HGB compact enrichi, log-normal hétéroscédastique régularisé sur la queue et logistique ordinale partagée. Les CDF sont combinées aux poids 1:1:2:2:1, puis inversées à 0,5. Le candidat final combine 75 % de cette médiane avec 25 % de l'expert HGB auxiliaire recalibré, avec variables de prix/transport/expert et autres métadonnées.

## Ablations globales

| Candidat | MAE moyenne |
|---|---:|
| P92 | 2,855445 |
| Premier ensemble (6 modèles ponctuels) | 2,819417 |
| Ensemble ponctuel sans LAD | 2,807674 |
| Pool CDF pondéré | 2,801739 |
| **P93 (75 % CDF + 25 % auxiliaire)** | **2,795361** |

Le champ Tobit censuré à 0,3 (hypothèse prédictive, mécanisme non établi) n'apporte pas de gain supplémentaire robuste par rapport au P93 retenu. Non inclus. Les modèles auxiliaires faibles individuellement ne sont jamais substitués au modèle principal.

## Segments

Gains moyens vs P92 (unités MAE dans chaque segment, deux partitions):
- Y > 0,3 (2671 lignes): +0,04123
- Y = 0 (1787): +0,06018
- Y = 0,3 (542): +0,15268
- Anciens négociables sans km (492): +0,16956
- Négociables particuliers: +0,06964; professionnels: +0,07741.

Les groupes définis par Y constituent des diagnostics ex post, pas des règles accessibles à l'inférence.

## Validation et limites

Pour chaque pli externe, les 4 000 lignes d'entraînement sont seules utilisées pour toutes les références et experts. La calibration apprend sur environ 800 lignes des 1 000 prédictions T4 hors pli, en sous-plis GroupKFold par vendeur, et est évaluée sur les quelque 200 autres. Les anciennes partitions externes peuvent contenir des vendeurs communs, mais les nouveaux voisinages excluent le vendeur identique; aucun identifiant n'est un prédicteur. n_messages est exclu. Aucun modèle externe ou nouvelle donnée.

Le candidat a été sélectionné après exploration de plusieurs variantes sur les mêmes partitions; aucune confirmation indépendante ni score test obtenu. Les poids 1:1:2:2:1 et 75:25 sont des choix exploratoires; ne pas interpréter le bootstrap comme un test confirmatoire. Les GP peuvent atteindre des bornes d'optimisation. L'interpolation de quantiles est une approximation. Le transport à partir des PIT n'est pas une reconstruction exacte de P22.

La prédiction test utilise les 5 000 observations pour les nouveaux experts et les archives T4 de submission12, puis dix calibrateurs ajustés chacun sur 1 000 OOF. Cela diffère de la calibration à 800 sur les plis, ce qui est un risque de transfert. Une soumission éventuelle reste une décision de l'utilisateur après contrôle local; aucune soumission effectuée.
