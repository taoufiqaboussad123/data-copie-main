# P88 — Oracle Analysis

## Protocoles et statut

Les matrices ont été reconstruite par `prepare_oof_inputs.py` puis analysées par `oracle_analysis.py`. P83-quater (graines 84471613, 84471614) est la comparaison principale, car elle contient la référence actuelle S11 et T3/T4 sous partitions vérifiées. Les deux graines recouvrent les mêmes annonces : elles mesurent la sensibilité au partitionnement, pas deux confirmations indépendantes. La matrice historique 220319 agrège plusieurs familles, des variantes dérivées et leurs mélanges; elle sert uniquement à auditer l’historique. Les prédictions par ligne et les résidus sont exportés dans les sous-dossiers `oracle_p83_*` et `oracle_legacy_220319`.

L’oracle par observation minimise `|y_i-p_ij|` en choisissant le meilleur modèle après avoir vu `y_i`. L’oracle segmentaire choisit un unique expert par groupe de features connues au test, mais ce choix de groupe a lui aussi été fait après avoir vu toutes les cibles. Les deux sont des diagnostics irréalisables tels quels. L’optimisation globale des poids a été ajustée et scorée sur les mêmes OOF : ce score est optimiste et ne constitue pas une validation d’un ensemble.

## P83-quater — performances, résidus et oracles

| Seed | S11 MAE | T3 MAE | T4 MAE | Oracle par observation | Gain Oracle vs T4 | Corrélation résiduelle S11/T3 | Mix global LP, MAE même OOF | Gain mix vs T4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 84471613 | 2,99551 | 2,98768 | **2,94481** | 2,45102 | 0,49379 | 0,93257 | 2,94463 | 0,00018 |
| 84471614 | 2,99462 | 3,01991 | **2,95445** | 2,45568 | 0,49876 | 0,92887 | 2,95393 | 0,00052 |

Les résidus de T4 restent très corrélés à S11 (0,98262 / 0,98146) et à T3 (0,98337 / 0,98265). Le mix global optimal met seulement des poids 46,57 % S11 / 53,43 % T3 pour la graine 84471613, puis 53,98 % / 46,02 % pour 84471614; T4 est exactement le mélange 50/50. Le gain du meilleur poids sur les mêmes OOF est inférieur à 0,001 dans les deux cas. Les MAE par pli sont dans les fichiers `summary.json` correspondants.

L’oracle observationnel attribue S11 comme meilleur à environ 60,5 % des lignes, T3 à environ 35,3 %, et T4 à environ 4 %. La réduction d’environ 0,49 point par rapport à T4 est un plafond qui révèle des erreurs différentes, mais elle dépend du choix après observation de la cible. La corrélation élevée des résidus et l’absence de gain du mix global montrent qu’un poids constant n’exploite pratiquement rien de plus.

### Meilleur expert fixe par segment (oracle segmentaire)

| Segment | Seed 84471613 : meilleur fixe | MAE | Part de l’erreur absolue T4 | Seed 84471614 : meilleur fixe | MAE | Part de l’erreur absolue T4 |
|---|---|---:|---:|---|---:|---:|
| Ensemble | T4 | 2,94481 | 100 % | T4 | 2,95445 | 100 % |
| Prix fermes | S11/T3/T4 identiques | 1,99818 | 16,37 % | S11/T3/T4 identiques | 1,99489 | 16,29 % |
| Négociables | T4 | 3,24571 | 83,63 % | T4 | 3,25946 | 83,71 % |
| Kilométrage absent | S11 | 5,48736 | 30,77 % | S11 | 5,49218 | 30,45 % |
| Kilométrage présent | T4 | 2,43619 | 69,23 % | T4 | 2,45553 | 69,55 % |
| Anciens (≤2011) | T4 | 4,26299 | 55,18 % | T4 | 4,25619 | 54,92 % |
| Récents (>2011) | T4 | 2,13276 | 44,82 % | T4 | 2,15253 | 45,08 % |
| Anciens, négociables, sans km | S11 | 6,29105 | 21,43 % | S11 | 6,28814 | 21,02 % |

Les parts se recouvrent sauf les partitions explicites; elles ne doivent pas être additionnées. Les 492 anciens négociables sans km représentent environ 9,84 % des annonces et 21 % de l’erreur absolue T4. C’est le segment de perte élevé le plus stable; l’expert fixe S11 y est légèrement meilleur que T4, tandis que T4 reste meilleur sur l’ensemble.

## Historique 220319 — diagnostic de 28 colonnes OOF

Cette matrice inclut des modèles/variantes P31, P36, P45 et P83-ter. Elle contient de nombreux blends construits à partir des mêmes briques, ainsi qu’un doublon P45/P83-ter. La redondance est donc élevée et l’Oracle observationnel est encore plus optimiste.

- Meilleur modèle fixe : P83-ter T4, MAE 2,95065.
- Oracle observationnel : 1,86365, soit un gain irréalisable de 1,087 point.
- Mix convexe global ajusté sur les mêmes 5 000 OOF : 2,95044, gain optimiste de seulement 0,00021. Poids retenus : P45 weighted 5,27 %, P83-ter T0 48,21 %, T3 46,52 %; les autres poids sont nuls.
- Meilleur modèle fixe par segment : T4 sur la plupart des groupes, hors prix fermes où les prédictions S9 sont identiques, et certains sous-groupes avec km absent où les variantes précédentes se disputent de faibles écarts.

Le contraste entre le grand Oracle observationnel et le mix global quasi nul est déterminant : les experts ne se gagnent pas en moyenne quand on choisit leurs poids sans connaître la cible. Il reste théoriquement possible qu’un mécanisme conditionnel exploite les gains ligne par ligne, mais le modèle qui prédit le gagnant doit être évalué sans contamination extérieure.

## La complémentarité est-elle prédictible au test ?

Une règle observable simple, choisie après lecture du résultat segmentaire — S11 si le km manque, sinon T4 — a été calculée à titre de dépistage, sans apprentissage de gate. Elle utilise un champ connu au test.

| Seed | T4 MAE | Règle km manquant MAE | Gain | IC 95 % bootstrap vendeur | Gains par pli positifs |
|---|---:|---:|---:|---|---:|
| 84471613 | 2,94481 | 2,93414 | +0,01066 | [-0,00480 ; +0,02544] | 4/5 |
| 84471614 | 2,95445 | 2,95111 | +0,00333 | [-0,01181 ; +0,01849] | 4/5 |

Ces résultats sont exploratoires et les intervalles conditionnent sur les prédictions fixes et une règle suggérée par les mêmes données. Les deux gains sont sous 0,02 MAE et leurs intervalles couvrent zéro. La caractéristique km absent semble identifier une petite zone où S11 récupère une partie de la perte de T4, mais ne prédit pas assez de complémentarité pour justifier un gate coûteux.

L’oracle gain par observation ne doit pas être confondu avec sa prédictibilité : la sélection du minimum absolu d’erreur dépend mécaniquement de la cible. La forte corrélation entre désaccord absolu et gain Oracle mesure surtout l’espace de choix potentiel; elle ne donne pas la direction de l’expert gagnant. Aucun gate appris n’a été validé. En particulier, une CV du gate utilisant les mêmes prédictions OOF comme features pour les lignes d’entraînement serait contaminée si les modèles de base ont été ajustés sur le pli extérieur du gate. Une évaluation de gate exige de nouvelles prédictions de base imbriquées dans les plis du gate.

## Conclusion d’Oracle

- **Ne pas poursuivre le stacking global** : gain maximum observé du poids global optimisé <0,001 MAE, même en ajustant et scorant sur les mêmes OOF.
- **Ne pas lancer une mixture-of-experts complexe** : la règle connue la plus simple gagne au plus 0,01066 sur les deux graines, avec IC couvrant zéro et estimation réduite à 0,00333 sur l’autre partition.
- **Conserver T4 comme référence OOF actuelle**. Une spécialisation S11 pour km manquant reste une hypothèse à faible coût, pas un candidat confirmé.
- L’Oracle observationnel suggère une hétérogénéité résiduelle, mais la difficulté est de prédire le signe de la différence d’erreur. Aucune preuve de grande amélioration exploitable vers 2,80/2,70 n’émerge de ces experts.

Détails complets : `oracle_model_metrics.csv`, `oracle_segment_metrics.csv`, `oracle_p83_84471613/summary.json`, `oracle_p83_84471614/summary.json`, `oracle_legacy_220319/summary.json`. Les fichiers `per_observation.csv` contiennent les prédictions et erreurs absolues par ligne; la colonne Oracle est diagnostique seulement.
