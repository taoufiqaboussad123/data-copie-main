# P18 — apprentissage des différences entre véhicules appariés

## Décision

La Ridge par paires n’améliore pas P12 de façon robuste. P18 seul avec repli vers P12 est significativement moins bon sur ces OOF; le mélange fixe 50/50 est presque neutre, légèrement inférieur en moyenne, et son IC contient zéro. Le gain requis de 0,03 point et la stabilité sur les plis ne sont pas atteints. **P12 reste la référence.** P19 n’est pas lancée.

## Hypothèse et protocole

P16 avait observé une relation entre écart de prix et différence de remise dans des paires techniques. Dans les 171 paires négociables à km proches et avec un écart de prix supérieur à 22 %, la remise de l’annonce la plus chère était supérieure de 5,98 points en moyenne, contre 4,47 prévues par P12. C’était un constat descriptif, pas une démonstration de gain prédictif.

Le protocole a été préenregistré dans [PROTOCOLE.md](PROTOCOLE.md). P18 est une Ridge sans intercept, alpha 10, sur différences signées de log-prix, de kilométrage, de vendeur et d’historique d’entretien, avec interactions impaires prix–kilométrage. Les paires partagent exactement marque, modèle, année, cylindrée normalisée, carburant et boîte; elles sont négociables, de vendeurs distincts, à kilométrage connu avec au plus 30 000 km d’écart et à prix distinct. `service_history` reste utilisé, conformément à la clôture de P17.

Les paires sont générées uniquement dans le train externe de chaque pli. Aucune cible externe, aucun ajustement intermédiaire supervisé et aucun réglage sur les plis évalués ne sont utilisés. Le poids inverse du degré réduit l’influence des annonces présentes dans beaucoup de paires. La validation de chaque annonce est ancrée par la moyenne pondérée de `remise comparable + différence prédite`, avec un noyau triangulaire de distance kilométrique. Pour un prix ferme ou moins de trois vendeurs comparables, le repli est exactement la prédiction P12. Le mélange fixe utilise 50 % P12 et 50 % P18 uniquement sur les lignes fiables.

La symétrie a été vérifiée sur toutes les paires d’apprentissage des cinq plis : l’écart maximal entre `f(i,j)` et `−f(j,i)` est **0,000000 point**. Le calcul complet a duré environ **6 secondes**.

## Résultats globaux

Le gain est `MAE(P12) − MAE(candidat)`; une valeur négative indique une dégradation.

| Candidat | MAE OOF | Gain vs P12 | IC 95 % apparié, bootstrap vendeur |
|---|---:|---:|---:|
| P12 | **3,15903** | — | — |
| P18 seul, repli P12 si non fiable | 3,17365 | −0,01462 | [−0,02600 ; −0,00369] |
| P12/P18 50/50, repli P12 si non fiable | 3,16126 | −0,00223 | [−0,00797 ; +0,00339] |

L’intervalle du candidat P18 seul est entièrement négatif : sur cette validation, l’application du modèle dégrade les pertes. L’intervalle du mélange traverse zéro, mais son gain ponctuel est négatif, inférieur au seuil de −0,03 dans le sens souhaité et non stable.

## Plis et couverture

| Pli | P12 | P18 seul + repli | Gain | Mélange + repli | Gain | Comparables fiables |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,24467 | 3,28725 | −0,04258 | 3,26069 | −0,01603 | 30 |
| 2 | 3,12514 | 3,12687 | −0,00173 | 3,12060 | +0,00454 | 28 |
| 3 | 3,09546 | 3,08242 | +0,01305 | 3,08434 | +0,01112 | 26 |
| 4 | 3,18197 | 3,20442 | −0,02246 | 3,18752 | −0,00556 | 31 |
| 5 | 3,14793 | 3,16728 | −0,01935 | 3,15313 | −0,00520 | 21 |

Sur les 3 794 annonces négociables, **1 039 (27,4 %) ont au moins une annonce comparable**, mais seulement **136 (3,6 %) ont trois vendeurs comparables ou plus**, seuil de repli préétabli. Chaque pli contient 585 à 699 paires d’entraînement et 774 à 868 annonces distinctes dans ces paires. La couverture est donc faible au seuil jugé fiable. Sur les 136 lignes où P18 est appliqué, sa MAE est 2,686 contre 2,148 pour P12; l’ancrage par paires ne donne pas une bonne estimation du niveau individuel malgré la disponibilité de comparables.

Le mélange ne gagne que les plis 2 et 3 sur cinq, avec un gain maximal de 0,01112. P18 seul ne gagne que le pli 3.

## Coefficients et interprétation

Les coefficients moyens entre plis, remis à l’échelle des variables d’origine, sont : différence de log-prix **+17,04** points par unité, différence de km **+8,81** points par 100 000 km, écart professionnel **−2,47**, écart d’historique « oui » **−1,72**, écart « non » **+0,84**. Les interactions prix–km moyennent respectivement +18,96 et −12,64.

Le signe positif du prix est cohérent avec l’association descriptive de P16. Mais ces coefficients ne sont pas des effets causaux : ils varient selon le pli, sont conditionnels aux règles d’appariement et aux interactions, et n’aident pas suffisamment à reconstruire le niveau de remise de l’annonce. L’ancrage repose sur des remises d’annonces différentes, dont l’état ou la finition peuvent varier même quand les champs techniques concordent.

## Conclusion et limites

L’hypothèse de différences prédictives entre paires a un signal dans les coefficients, mais l’approche n’apporte pas de gain global. La couverture stricte est faible et la qualité de l’ancrage individuel est insuffisante. Les critères de poursuite ne sont pas remplis; conserver P12 et ne pas lancer P19 sans nouvelle décision.

Les intervalles bootstrap rééchantillonnent les vendeurs et sont conditionnels aux prédictions fixes; ils ne couvrent pas la variabilité d’un réentraînement, ni les réutilisations successives des mêmes plis. Les plis sont les cinq plis communs déjà employés en P9/P10/P12. Aucun résultat local ne prédit un score Kaggle.

## Fichiers reproductibles

- [PROTOCOLE.md](PROTOCOLE.md) — hypothèse, algorithme, seuils et repli préenregistrés.
- [run_p18.py](run_p18.py) — construction des paires et validation OOF à cinq plis.
- [p18_oof_predictions.npz](p18_oof_predictions.npz) — prédictions P12/P18 alignées, couverture et numéros de plis.
- [p18_summary.json](p18_summary.json), [p18_fold_scores.csv](p18_fold_scores.csv), [p18_fold_diagnostics.csv](p18_fold_diagnostics.csv) — métriques globales et par pli.
