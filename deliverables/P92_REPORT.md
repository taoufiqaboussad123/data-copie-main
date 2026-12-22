# P92 — Calibration distributionnelle et champs spatiaux privés

## Résultat local exploratoire

Reproduction exécutée sur les CSV officiels (train SHA-256 contrôlé) et les dix archives P83-quater-reprise. Aucun réentraînement de P22, T3 ou T4.

| Seed | T4 | P92 field_distmix | Gain | Plis gagnés |
|---|---:|---:|---:|---:|
| 84471613 | 2,944805 | 2,840836 | 0,103969 | 5/5 |
| 84471614 | 2,954446 | 2,870054 | 0,084391 | 5/5 |
| Moyenne | 2,949625 | 2,855445 | 0,094180 | 10/10 |

Bootstrap vendeur conditionnel aux OOF et aux choix du modèle: [0,068964 ; 0,120036]. Les deux seeds réutilisent les mêmes 5 000 annonces, donc ce ne sont pas deux échantillons indépendants. À titre diagnostique uniquement, moyenner les deux prédictions par annonce donne 2,816276, contre 2,926948 pour la moyenne des T4. Ne pas comparer ce score à un T4 à une seule graine ni à un score Kaggle.

## Mécanisme

- GP Matérn pour estimer localement les probabilités de concession minimale des particuliers; AUC 0,78275 et 0,79250 parmi les particuliers négociables à remise positive.
- Champs spatiaux anisotropes: probabilité de faible distance à zéro, atome 0,3, log-remise, PIT historique, résidus d'un modèle non spatial honnêtement cross-fitté dans le train externe.
- Statistiques de noyau par ville et type de vendeur; même vendeur exclu de chaque poids et de chaque moyenne de repli. GP privés, dont les vendeurs sont uniques dans le train. Les IDs ne sont jamais des prédicteurs, n_messages est exclu.
- Deux classifieurs p0=P(Y=0), pL=P(Y<=0,3); imposer pL>=p0. Si p0>=0,5 prédire 0; sinon si pL>=0,5 prédire 0,3; sinon inverser les quantiles de la queue à tau=(0,5-pL)/(1-pL). Les quantiles de la queue sont conditionnels à Y>0,3 et appris sur le résidu de T4. Interpolation approximative, tau tronqué à la grille de quantiles disponible.
- Candidat principal field_distmix = 50% médiane atomique calibrée + 50% médiane distributionnelle spatiale.

## Protocole et limites

Dans chaque pli historique, les champs n'utilisent que les 4 000 lignes du train externe; le calibrateur apprend sur quatre cinquièmes (environ 800 lignes) du pli externe, groupés par vendeur, et prédit sur le cinquième restant. T4 étant fixé hors pli, aucune cible des lignes à prédire n'intervient dans l'ajustement. Les plis de base historiques ne sont pas disjoints par vendeur, mais le postprocesseur groupe ses sous-plis et exclut le même vendeur des statistiques spatiales. Les avertissements de convergence GP aux bornes sont conservés et ne constituent pas une preuve d'optimum. Candidats et hyperparamètres explorés sur les mêmes données; aucune confirmation indépendante. Ce n'est pas une preuve de baisse de score public ni de généralisation vers 2,70.

La variante --predict emploie le T4 de l'archive test submission12/run1.npz et moyenne dix calibrateurs ajustés chacun sur 1 000 OOF d'un pli externe. Le train test complet dispose de 5 000 références spatiales contre 4 000 en validation; ce décalage de régime reste une limite. Le script refuse de générer un CSV si le gain local est inférieur à 0,05 pour l'une des seeds, moins de quatre plis sont gagnés ou l'IC conditionnel contient zéro. Aucun envoi Kaggle.

## Reproduction

Depuis la racine du dépôt contenant les données et archives:
python p92_advanced_spatial_hurdle.py --root . --output research/campagne_p92 --predict

Sans --predict, seules les sorties OOF et les métriques sont générées. Le répertoire de sortie doit être neuf. Ne pas modifier les archives historiques.
