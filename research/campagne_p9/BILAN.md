# P9 — cible Ridge généralisée par `lambda`

## Résumé

La seule modification évaluée est la cible de la Ridge auxiliaire :

`Z_lambda = log(P) + lambda × log(1 − discount/100)`.

Les matrices de conception, Ridge (`alpha=1.5`, solver `lsqr`), HGB médian, correcteur résiduel, graines et nombre de plis internes sont conservés. Chaque estimation auxiliaire du prix est reconstruite hors pli, y compris pour apprendre le correcteur résiduel. La comparaison porte sur les plis 1 et 2 de KFold, graine **947123**, identiques pour toutes les valeurs lambda. La partition réservée **8173 et 9029** n’a pas été consultée.

| Lambda | Pli 1 MAE | Gain pli 1 vs λ=1 | Pli 2 MAE | Gain pli 2 vs λ=1 | MAE moyenne des deux plis | Gain moyen |
|---:|---:|---:|---:|---:|---:|---:|
| 1,0 (référence) | 3,30814 | — | 3,15451 | — | **3,23132** | — |
| 1,5 | 3,28453 | +0,02361 | 3,18606 | −0,03155 | 3,23529 | −0,00397 |
| 2,0 | 3,24288 | +0,06526 | 3,17297 | −0,01846 | **3,20792** | **+0,02340** |
| 3,0 | 3,28745 | +0,02069 | 3,21342 | −0,05891 | 3,25043 | −0,01911 |

Un gain positif indique une réduction de MAE par rapport à lambda 1. Lambda 2 est le seul résultat moyen favorable, mais son gain est inférieur à 0,03 et change de signe entre les plis. Les moyennes de cet écran exploratoire ne sont pas directement comparables à la confirmation P3 de 3,20607.

## Parité avec l’architecture actuelle

Pour lambda 1, la fonction Ridge originale `decote.ridge` a été appelée telle quelle. Sur le pli 1, le maximum de la différence entre ses prédictions et celles du comparateur gelé `temoin.compare(..., dec.ridge, dec.arms)['decote_net']` est **0,0**. Les deux plis externes partagent les mêmes observations pour chaque valeur de lambda. La cible Ridge et ses estimations sont recalculées dans les plis externes et internes; HGB et correction des résidus conservent leurs paramètres actuels.

## Résultats par sous-groupe

Les effectifs ci-dessous regroupent les deux plis. Ils sont différents de l’ensemble train; cette table sert à localiser l’effet, pas à confirmer une généralisation.

| Segment | n | λ=1 MAE | λ=1,5 MAE | λ=2 MAE | λ=3 MAE | Gain λ=2 vs λ=1 |
|---|---:|---:|---:|---:|---:|---:|
| Toutes les annonces | 2 000 | 3,2313 | 3,2353 | 3,2079 | 3,2504 | +0,0234 |
| Négociables | 1 531 | 3,5849 | 3,5901 | 3,5544 | 3,6099 | +0,0306 |
| Négociables, professionnels | 581 | 3,4623 | 3,4388 | 3,4102 | 3,4921 | +0,0521 |
| Négociables, particuliers | 950 | 3,6599 | 3,6827 | 3,6425 | 3,6819 | +0,0174 |
| Année ≤ 2011 | 794 | 4,6099 | 4,6360 | 4,5727 | 4,6587 | +0,0372 |
| Année > 2011 | 1 206 | 2,3237 | 2,3131 | 2,3094 | 2,3232 | +0,0143 |
| Kilométrage manquant | 331 | 5,7528 | 5,7975 | 5,7014 | 5,8341 | +0,0514 |
| Kilométrage observé | 1 669 | 2,7313 | 2,7272 | 2,7134 | 2,7380 | +0,0178 |

Le gain de lambda 2 apparaît chez les professionnels et les annonces sans kilométrage dans **chacun des deux plis**. En revanche, la MAE globale se dégrade au pli 2 et les particuliers perdent sur ce pli. Le segment « année ≤ 2011 » est lui aussi instable : gain de 0,142 au pli 1, perte de 0,065 au pli 2. Les prix fermes sont tous prédits à zéro et leur score ne change donc pas avec lambda.

## Calibration de la médiane

La moyenne du résidu signé n’est pas utilisée comme critère de correction. Pour tenir compte des égalités de la cible, la calibration est décrite par les deux parts `P(y < prédiction)` et `P(y ≤ prédiction)`. Une médiane conditionnelle doit placer 50 % entre ces deux quantités; l’intervalle dû aux égalités est donc informatif.

| Segment / λ | Part sous la prédiction (`y < ŷ`) | Part sous ou égale (`y ≤ ŷ`) | Médiane du résidu `y − ŷ` |
|---|---:|---:|---:|
| Toutes / 1 | 0,363 | 0,584 | 0,000 |
| Toutes / 1,5 | 0,369 | 0,595 | 0,000 |
| Toutes / 2 | 0,364 | 0,591 | 0,000 |
| Toutes / 3 | 0,369 | 0,591 | 0,000 |
| Négociables / 1 | 0,474 | 0,507 | +0,016 |
| Négociables / 1,5 | 0,482 | 0,521 | 0,000 |
| Négociables / 2 | 0,475 | 0,517 | 0,000 |
| Négociables / 3 | 0,481 | 0,517 | 0,000 |

Les quatre valeurs respectent grossièrement la condition de médiane, compte tenu des égalités; lambda 2 n’apporte pas une amélioration nette de calibration globale. La fraction de remises exactement égales à zéro contribue aux intervalles larges des résultats globaux.

## La cible ajoute-t-elle un signal économique ?

Sur les valeurs auxiliaires prédites hors pli, lambda 1 prédit `Z_1`, le log du prix net de transaction. Pour lambda supérieur à 1, `exp(Z_lambda)` n’est plus un prix de transaction attendu : c’est un pseudo-prix `P × (1 − discount/100)^lambda`, qui conserve explicitement la remise cible. Ce n’est donc pas, sans hypothèses supplémentaires, une mesure indépendante de la valeur intrinsèque du véhicule.

| λ | MAE OOF de `Z_lambda` sur sa propre échelle | Corrélation OOF | MAE de log-prix net après inversion algébrique | Corrélation après inversion |
|---:|---:|---:|---:|---:|
| 1,0 | 0,1583 | 0,9726 | 0,1583 | 0,9726 |
| 1,5 | 0,1620 | 0,9726 | 0,1080 | 0,9878 |
| 2,0 | 0,1705 | 0,9712 | 0,0852 | 0,9927 |
| 3,0 | 0,1982 | 0,9648 | 0,0661 | 0,9958 |

L’erreur sur la cible propre `Z_lambda` augmente avec lambda. L’erreur reconstruite de log-prix net baisse, mais l’inversion divise par lambda et rapproche mécaniquement l’estimation de `log(P)`; le prix net est lui-même généralement proche du prix affiché. Cette baisse ne suffit donc pas à prouver que la Ridge récupère une meilleure valeur intrinsèque indépendante. Le seul indicateur prédictif décisionnel reste la MAE finale de remise, où le gain de lambda 2 est faible et non stable.

## Coût et intégrité

- Temps écoulé mesuré : **464,8 secondes** (environ 7 min 45 s) pour les quatre variantes sur deux plis, plus le contrôle de parité.
- Données officielles du train uniquement; pas de données externes, enrichissement, modèle préentraîné ou `n_messages`.
- Aucun test Kaggle n’a été prédit. Aucun score public n’a servi au réglage.
- Les empreintes du modèle et du CSV de la cinquième soumission correspondent toujours au manifeste officiel. Aucun de ces fichiers n’a été modifié.
- Aucune soumission Kaggle, aucun commit ni push.

## Conclusion et étape suivante

Lambda 2 présente un signal à poursuivre pour certains sous-groupes — professionnels négociables et km manquant — mais il ne dépasse pas 0,03 de gain moyen global et perd au second pli sur l’ensemble. Il ne faut pas le promouvoir à partir de ces deux plis seuls. La dernière phrase de la demande initiale étant tronquée après « un gain plus faible mais scientifiquement… », aucune règle de passage en confirmation n’a été inférée et les partitions réservées n’ont pas été ouvertes.

Résultats reproductibles : `run_lambda_screen.py`, `lambda_fold_scores.csv`, `lambda_segment_metrics.csv`, `lambda_auxiliary_metrics.csv`, `lambda_oof_predictions.npz` et `lambda_screen.json`. Le diagnostic d’échelle auxiliaire corrigé peut être recalculé avec `recompute_auxiliary_metrics.py`.
