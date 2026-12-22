# P90 — Rapport final

## Décision

**Aucun nouveau modèle P90 n'améliore T4.** Les voisinages empiriques adaptés apprennent certains taux de masses ponctuelles et battent le contrôle de voisins aléatoires, mais leurs médianes conditionnelles restent nettement moins bonnes que T4. Le meilleur espace local atteint **4,15400 MAE OOF**, contre **2,94481** pour T4; il perd sur les 5 plis. Après le diagnostic, deux pilotes diagonaux supervisés très limités ont été exécutés selon un amendement exploratoire; ils échouent également. L'arrêt est maintenu avant proximité honnête d'arbres, Siamese, correction résiduelle ou stacking.

## Résultats principaux

| Candidat OOF, P83 seed 84471613 | MAE | Gain T4 – candidat | Plis gagnés | IC apparié vendeur du gain |
|---|---:|---:|---:|---:|
| T4 | **2,94481** | — | — | — |
| Médiane locale, features originales mixtes, paramètres choisis en CV vendeur | 4,15400 | -1,20920 | 0/5 | [-1,33659; -1,07945] |
| Médiane locale catégorielle | 4,20088 | -1,25608 | 0/5 | [-1,40408; -1,12155] |
| Médiane locale économique | 4,81878 | -1,87398 | 0/5 | [-1,99150; -1,75686] |
| Médiane de 35 voisins aléatoires | 5,23090 | -2,28610 | 0/5 | [-2,45368; -2,14087] |

Les deux seeds P83 portent sur les mêmes 5 000 annonces; seule la première a servi au dépistage. Les IC sont conditionnels aux prédictions et aux vendeurs observés, pas une confirmation indépendante.


## Pilote de métrique supervisée (exploratoire, post-diagnostic)

Après les diagnostics classiques, le résultat initial avait satisfait la règle d'arrêt; l'amendement `SUPERVISED_METRIC_AMENDMENT.md` a néanmoins autorisé deux pilotes simples pour tester directement l'hypothèse centrale, sans élargir la recherche.

- **Objectif A, similarité continue** : métrique diagonale positive sur quatre variables économiques et sept discordances catégorielles. Elle minimise une perte quadratique régularisée entre distance pondérée et différence absolue de cible sur 30 000 paires entraînement à vendeurs distincts, avec normalisation et projection sur le simplexe.
- **Objectif B, médiane directe** : sélection interne, par MAE et GroupKFold vendeur à trois plis, entre 13 métriques positives très proches du poids uniforme. Le mélange conserve 80 % du poids uniforme; une petite pénalité resserre encore les poids. Aucun seuil de cible ou modèle externe n'est utilisé.
- Les deux utilisent k=35 et un noyau gaussien h/d35=1, fixés; voisinages sans annonces du vendeur de requête. Le test externe ne choisit aucun poids. B est réajusté uniquement dans le train du pli externe. Ces scores sont exploratoires car conçus après lecture des diagnostics.

| Pilote | Résultat OOF | Gain vs T4 | IC 95 % bootstrap vendeur | Plis gagnés | Corr. résidus T4 |
|---|---:|---:|---:|---:|---:|
| A — distances de cibles continues | 4.55034 MAE, gain T4-candidat -1.60553, IC vendeur [-1.76437; -1.46460], 0/5 plis gagnés, corrélation résidus avec T4 0.708 |
| B — sélection interne directe MAE | 3.96532 MAE, gain T4-candidat -1.02051, IC vendeur [-1.12622; -0.92417], 0/5 plis gagnés, corrélation résidus avec T4 0.825 |

Les deux perdent sur les cinq plis, et les intervalles de gain sont entièrement négatifs. A échoue aussi à traduire la similarité des distances-cibles en médiane locale précise. B fait mieux qu'A et que les espaces locaux naïfs, mais reste à plus d'un point de T4. Les tableaux de segments et les poids par pli figurent dans `SEGMENT_RESULTS.csv`, `supervised_metric_weights.json` et `supervised_metric_fold_results.csv`. Cette issue invalide l'hypothèse que ces métriques diagonales parcimonieuses rendent un voisinage local compétitif sur ces variables.

## Ce que le diagnostic apprend

Les features locales contiennent de l'information par rapport à des voisins choisis aléatoirement : le meilleur espace gagne environ 1,08 point contre ce contrôle. Les distributions locales améliorent aussi le Brier de P(Y=0), de 0,22967 (prévalence constante) à 0,14660–0,16598, et modestement celui de P(Y=0,3), de 0,09665 à 0,09224–0,09282.

Cela ne localise pas suffisamment la médiane : l'IQR moyen des cibles voisines est de 7,8 à 9,1 points, les corrélations de résidus avec T4 restent de 0,70 à 0,78, et les modèles locaux perdent de 1,21 à 1,87 point au global. Aucun ne bat T4 dans les segments fixés : négociables, anciens, km manquant, particuliers, prix bas ou anciens négociables sans km. La calibration des deux atomes ne suffit donc pas à estimer la queue conditionnelle.

## Nouveauté et décisions par candidat

- **Audit historique :** KNN générique et médianes pondérées locales ont échoué en P7; QRF/proximité de forêt a perdu 0,482 point en P8 sur deux plis; noyau quantile P20-C et RBF-SVR P37 ont perdu; les voisinages géographiques P43-P54 ont déjà été exploités, avec gains confirmés de la géographie contre les anciennes baselines mais très faibles incréments locaux par la suite. P90 ne répète aucun de ces modèles.
- **Métrique supervisée (objectifs A/B) :** pilotes exploratoires exécutés après amendement; ils perdent respectivement 1,61 et 1,02 MAE contre T4, avec 0/5 plis gagnés et IC vendeur entièrement négatifs. Ces formulations diagonales sont rejetées.
- **Proximité honnête d'arbres :** non entraînée. La QRF standard a déjà été évaluée, et le contrôle de voisinage est trop faible pour justifier le coût d'un nouveau modèle forestier.
- **Siamese/embeddings :** non entraînés; P63-A avait déjà perdu nettement et les diagnostics locaux n'apportent pas de potentiel supplémentaire.
- **Correction locale des résidus :** non entraînée. Les OOF aplaties ne sont pas utilisées pour la former. La source P83 exacte est disponible, mais sans candidat local ni biais médian stable, produire une couche T4 imbriquée coûteuse ne franchit pas le seuil de justification.
- **Stacking :** aucun test, car le candidat autonome perd fortement; pas de mélange post-hoc.

## Validation et limites

P83 seed 84471613 est gardée à l'identique pour la comparaison T4. Ses plis sont KFold par ligne et partagent environ 39–41 % des lignes de validation avec des vendeurs du train. P90 conserve ces plis pour l'appariement, fait ses sélections internes par GroupKFold vendeur et retire du voisinage toutes les annonces du même vendeur. Il n'y a aucun duplicat exact de ligne; 701 annonces partagent cependant une signature véhicule plus large, ce qui n'est pas une fuite puisque le vendeur est exclu et les cibles restent dans le train autorisé.

Aucune partition indépendante n'est disponible après les campagnes précédentes. Les résultats P90 restent exploratoires; aucune soumission Kaggle ni aucun tuning leaderboard n'a eu lieu. `id`, `seller_id` et `n_messages` ne sont pas des coordonnées.

## Artefacts

- [Audit historique](HISTORICAL_AUDIT.md), [diagnostics métriques](METRIC_LEARNING_DIAGNOSTICS.md), [médiane adaptative](ADAPTIVE_MEDIAN.md), [proximité d'arbres](TREE_PROXIMITY.md).
- Scripts : `adaptive_median_diagnostic.py`, `summarize_diagnostics.py`, `supervised_metric_pilot.py`, `finalize_p90.py`.
- OOF locale : `adaptive_median_oof.csv`, `supervised_metric_oof.csv`; résultats et segments : `EXPERIMENT_RESULTS.csv`, `SEGMENT_RESULTS.csv`, `adaptive_median_fold_results.csv`, `adaptive_median_segment_summary.csv`.
- Configurations et amendement du pilote : `config.json`, `SUPERVISED_METRIC_AMENDMENT.md`; contrôle des IDs/doublons/vendeurs : `data_integrity_diagnostics.json`.

Aucun fichier P0-P89 n'a été modifié.
