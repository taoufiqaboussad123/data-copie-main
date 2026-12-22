# P14 — modèles probabilistes à régimes latents

## Question et protocole

P14 reprend la deuxième piste du [plan P12](../campagne_p12/PLAN.md) : une faible concession et une forte concession peuvent être deux régimes latents. La cible est la remise publiée en points de pourcentage.

La comparaison a été gelée sur les plis 1 et 2 de P12, KFold mélangé, graine `947123` : 4 000 observations d'apprentissage et 1 000 de validation par pli. Le témoin est exactement le P12 OOF 50/50 : moyenne des prédictions P9 lambda 1 et P10 rang 2 archivées. Sa MAE sur ces deux plis est 3,18491.

Pour `decote_net`, l'écart au prix de marché est reconstruit séparément dans chaque pli par `validation.features(..., "deux", ..., inside=False)`. Cette fonction produit des estimations de prix strictement OOF pour les lignes d'apprentissage et exclut le pli externe pour les lignes évaluées. Les prédictions P12 ne sont jamais des entrées du modèle P14 : elles servent uniquement au score comparatif. Aucun identifiant vendeur, `n_messages`, test, donnée externe ou modèle préentraîné n'est utilisé.

Les trois variantes partagent une tête multinomiale estimant séparément les probabilités des atomes à 0 % et 0,3 %. Au-delà de 0,3 %, elles ajustent par vraisemblance une loi logistique tronquée à 0,35 %, avec vraisemblance d'intervalle de largeur 0,1. Elles diffèrent uniquement par la distribution conditionnelle positive :

1. `single` : une composante;
2. `constant` : deux composantes et un poids de mélange constant;
3. `conditional` : deux composantes et un poids dépendant des caractéristiques de présentation, complétude, vendeur et véhicule.

La prédiction est la médiane discrète de la loi complète : masse en 0, masse en 0,3, puis bins positifs de 0,1. Les deux initialisations déterministes prévues pour les mélanges sont conservées; on retient celle dont la vraisemblance pénalisée d'apprentissage est la meilleure.

## Résultats globaux

| Modèle | MAE pli 1 | MAE pli 2 | MAE regroupée (2 000 lignes) | Gain vs P12 |
|---|---:|---:|---:|---:|
| P12 50/50 | 3,24467 | 3,12514 | **3,18491** | — |
| Une composante | 3,69070 | 3,64500 | 3,66785 | −0,48294 |
| Deux composantes, poids constant | 3,71430 | 3,72190 | 3,71810 | −0,53319 |
| Deux composantes, poids conditionnel | **3,68970** | 3,66690 | 3,67830 | −0,49339 |

Les gains appariés sont négatifs sur les deux plis pour les trois modèles. Le meilleur intervalle bootstrap apparié par vendeur parmi ces candidats, celui de la variante à une composante, est **[−0,607 ; −0,359]** pour `P12 MAE − candidat MAE` (3 000 rééchantillonnages). Aucun des tirages ne donne un gain positif. Les optimisations ont convergé en 24 à 31 itérations pour la meilleure initialisation.

La vraisemblance conditionnelle complète s'améliore légèrement avec les poids conditionnels (NLL moyenne 3,4838, contre 3,4885 pour une composante), mais cette différence ne se traduit pas en médiane conditionnelle plus précise : la MAE de la variante conditionnelle est de 3,6783. La sélection se fait donc sur la MAE, pas sur la seule vraisemblance.

## Masses à 0 % et 0,3 %

Sur le train officiel complet, 1 787 remises sont à 0 % (35,74 %) et 542 à 0,3 % (10,84 %). Sur les 2 000 lignes de validation réunies, les taux observés sont 36,10 % et 10,35 %. La tête multinomiale prédit en moyenne 34,98 % à 0 et 10,82 % à 0,3 %. Elle approche les fréquences marginales, même si le taux de 0,3 % est légèrement trop élevé dans le pli 2 (10,98 % prédit contre 9,30 % observé). Ces probabilités sont communes aux trois variantes; elles ne suffisent donc pas à faire gagner leur médiane face à P12.

Le premier prototype, conservé dans `run_initial_20261214`, traitait 0,3 % comme un bin ordinaire de la loi continue. Il reproduisait mal cette masse. Il est archivé comme prototype intermédiaire, pas comme résultat final. La comparaison décisionnelle utilise la version corrigée qui isole explicitement 0 et 0,3 %, dans [`run_final_explicit_atoms_20261214`](run_final_explicit_atoms_20261214/summary.json).

## Segments difficiles

Ces segments sont descriptifs, et les seuils de remise sont utilisés après prédiction uniquement pour analyser les erreurs.

| Segment (deux plis) | n | P12 | Une composante | Deux, constant | Deux, conditionnel |
|---|---:|---:|---:|---:|---:|
| Négociables | 1 531 | 3,524 | 4,170 | 4,230 | 4,179 |
| Négociables, kilométrage manquant | 259 | 6,267 | 6,602 | 6,713 | 6,501 |
| Négociables, véhicules anciens (≤2011) | 609 | 5,054 | 5,622 | 5,780 | 5,658 |
| Kilométrage manquant, tous prix | 331 | 5,713 | 5,788 | 5,905 | 5,722 |
| Remise observée ≥15 % (diagnostic) | 213 | 10,143 | 12,457 | 13,473 | 12,897 |
| Remise observée ≥25 % (diagnostic) | 40 | 16,828 | 19,800 | 21,225 | 20,290 |

Les trois modèles perdent sur les fortes remises, avec un écart qui s'accroît dans la queue. La variante conditionnelle réduit un peu la perte des deux composantes à poids constant, mais ne rattrape pas P12. Le résultat est proche de P12 pour l'ensemble des kilométrages manquants seulement parce que ce groupe inclut les annonces à prix ferme; parmi les négociables sans kilométrage, l'écart P12 reste de +0,234 point pour la variante conditionnelle.

## Décision

L'hypothèse des deux régimes n'est pas soutenue comme remplacement du témoin : la variante à une composante est la moins mauvaise en MAE regroupée, les deux mélanges ne l'améliorent pas, et tous les candidats perdent face à P12 sur chacun des deux plis. La calibration marginale des atomes est raisonnable, mais elle n'explique pas suffisamment la dispersion conditionnelle des remises pour améliorer la médiane. Les erreurs de fortes remises restent particulièrement coûteuses.

**Ne pas poursuivre aux plis 3–5.** Le résultat n'est pas prometteur selon le critère P12 et le signe est défavorable sur les deux plis. Ne pas passer à P15 sans revue de ce bilan. P12/`decote_net` et S7 restent inchangés; aucune partition réservée 8173/9029 n'a été chargée, aucune soumission n'a été créée ou envoyée, et aucun commit/push n'a été effectué.

## Reproduction et archives

Depuis un clone propre, lancer `just data` conformément au README, puis reconstruire les archives OOF de référence. Les fichiers `.npz` sont volontairement exclus de Git; ils contiennent des sorties ligne par ligne et se régénèrent ainsi :

```powershell
uv run python -B -m research.campagne_p9.run_lambda_screen
uv run python -B -m research.campagne_p9.complete_oof
uv run python -B -m research.campagne_p10.run_rank2_screen
uv run python -B -m research.campagne_p14.run_regimes
```

Chaque script amont utilise les partitions et graines indiquées dans ses archives. Le script P14 est [`run_regimes.py`](run_regimes.py). Les sorties finales sont dans [`run_final_explicit_atoms_20261214`](run_final_explicit_atoms_20261214/summary.json), avec scores par pli, segments, prédictions et résumé bootstrap. Le prototype antérieur est conservé séparément dans `run_initial_20261214`; aucun de ces résultats ne remplace ou ne modifie une soumission archivée. La reproductibilité de P14 a été vérifiée par un second run isolé : prédictions, scores, bootstrap et segments identiques.
