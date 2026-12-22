# P19 — composante du prix affiché associée au kilométrage absent

## Décision

Ni B ni C n’améliore P12. La référence P12 reste à **3,15903**; P19 ne justifie ni confirmation sur les partitions réservées ni changement de modèle. La piste n’est pas concluante sur la MAE. L’estimation de l’effet a toutefois une limite de support importante : les niveaux les plus comparables sont trop clairsemés et les niveaux larges dominent le repli. Il faut donc traiter son ampleur comme fragile, même si sa médiane est semblable d’un pli à l’autre.

## Protocole et exécution

Le protocole a été préenregistré dans [PROTOCOLE.md](PROTOCOLE.md) avant ajustement. Aucun kilométrage manquant n’a été imputé. L’association estimée est une différence de médianes de log-prix affiché, `δ = log(P | km absent) − log(P | km renseigné)`, calculée à travers une hiérarchie de groupes puis rétrécie vers le groupe parent. Elle n’utilise jamais `discount` ni `n_messages`.

Les configurations ont été appliquées aux deux branches P12 : A garde le mélange archivé; B ajoute à chaque modèle final une seule variable de décote d’affichage estimée hors pli; C ajuste seulement le différentiel auxiliaire (`marge_aux + δ`). Les poids du mélange sont restés fixés à 50/50. Dans chaque appel du pipeline, les effets des lignes d’apprentissage sont eux-mêmes calculés hors pli; les lignes de validation utilisent uniquement le pli d’apprentissage.

Les cinq plis communs 947123 sont terminés en **17 min 58 s**, sous le budget de 20 minutes. P12 reproduit exactement sa MAE de référence. Les empreintes des données d’entraînement et des OOF P9/P10 ont été vérifiées. Aucun test, donnée externe, modèle préentraîné ni partition réservée n’a été utilisé. Aucune soumission n’a été créée.

## Résultats globaux

Gain défini comme `MAE(A) − MAE(variante)`; un gain négatif indique une dégradation.

| Configuration | MAE OOF | Gain vs A | IC 95 % apparié, bootstrap vendeur |
|---|---:|---:|---:|
| **A — P12 inchangé** | **3,15903** | — | — |
| B — ajout de l’effet estimé au modèle de remise | 3,18483 | −0,02580 | [−0,05507 ; +0,00258] |
| C — auxiliaire neutralisé par l’effet estimé | 3,17915 | −0,02011 | [−0,05300 ; +0,01132] |

Les deux intervalles incluent zéro. Ni le gain d’au moins 0,03, ni une borne basse positive ne sont atteints.

## Gains par pli

| Pli | A | B | Gain B | C | Gain C |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,24467 | 3,25156 | −0,00689 | 3,23743 | +0,00724 |
| 2 | 3,12514 | 3,19824 | −0,07310 | 3,17324 | −0,04809 |
| 3 | 3,09546 | 3,12545 | −0,02999 | 3,10875 | −0,01329 |
| 4 | 3,18197 | 3,21071 | −0,02874 | 3,21995 | −0,03798 |
| 5 | 3,14793 | 3,13819 | +0,00974 | 3,15637 | −0,00844 |

Chaque variante ne gagne qu’un pli sur cinq. La dégradation au pli 2 pèse particulièrement sur les deux moyennes.

## Segments demandés

| Segment | n | A | B | Gain B | C | Gain C |
|---|---:|---:|---:|---:|---:|---:|
| Anciens négociables, km absent (année ≤ 2011) | 492 | 6,63539 | 6,78641 | −0,15101 | 6,81104 | −0,17565 |
| Récents négociables, km absent (année > 2011) | 142 | 4,53991 | 4,62135 | −0,08144 | 4,53490 | +0,00501 |
| Km renseigné | 4 184 | 2,65616 | 2,66647 | −0,01030 | 2,65972 | −0,00355 |
| Tous km absents | 816 | 5,73748 | 5,84270 | −0,10522 | 5,84251 | −0,10503 |

Le segment ancien sans kilométrage, l’un des plus difficiles, se dégrade nettement sous B et C. C est presque neutre sur les récents sans kilométrage, mais ce groupe ne compte que 142 annonces. Les lignes à kilométrage renseigné changent peu, comme attendu puisque `δ` leur est fixé à zéro; leur faible variation vient des effets de réentraînement et du mélange des branches.

## Stabilité et information déjà présente

Sur les 816 observations sans km en validation, la médiane OOF de `δ` est **−0,873 log-point**; l’intervalle interquartile va de −1,012 à −0,681. Les médianes des cinq plis sont −0,843, −0,833, −0,866, −0,895 et −0,896. Elles sont régulières entre plis, mais l’ordre de grandeur correspondrait à une différence de prix d’environ 58 % si on le convertissait directement en ratio. Il est très supérieur au contraste apparié de P16 (ratio médian −11,4 %); cette stabilité numérique ne suffit donc pas à établir que l’association est bien conditionnée.

Le diagnostic de support explique cette divergence. Au niveau exact marque-modèle-année-cylindrée-carburant-boîte, seulement **5 à 10 strates** par train externe atteignent le minimum préenregistré de 2 annonces sans km et 3 avec km. Ces strates ne couvrent que **1 à 4** annonces sans km du pli de validation. La plupart des effets s’appuient donc sur des groupes plus larges, où la composition des véhicules peut expliquer une partie de la baisse de prix. Le tableau détaillé est dans [p19_matched_support_diagnostics.csv](p19_matched_support_diagnostics.csv).

Parmi les annonces sans km, la corrélation de `δ` avec l’écart de prix de marché existant varie de −0,122 à +0,011 selon le pli; celle avec l’auxiliaire log-net P12 varie de −0,116 à +0,144. La nouvelle variable n’est donc pas une simple copie linéaire de ces auxiliaires. Mais l’absence de forte corrélation ne garantit pas un signal utile : B et C n’améliorent pas la MAE, et l’estimation est peu soutenue par les comparables techniques fins.

## Conclusion et limites

Les données soutiennent une association brute entre absence de kilométrage et prix, et P16 suggère qu’une partie subsiste dans des comparaisons de véhicules techniques proches. P19 n’arrive pas à exploiter cette association pour mieux prévoir les remises : les effets estimés par repli sont très négatifs et semblent dominés par la composition des groupes larges; leur ajout dégrade la MAE globale et les anciens sans km. **Conserver P12 et ne pas poursuivre cette piste avec cette estimation.** Les résultats décrivent une association, pas l’effet causal de l’absence d’information.

## Artefacts

- [PROTOCOLE.md](PROTOCOLE.md) — préenregistrement.
- [run_p19.py](run_p19.py) — construction hors pli et comparaison A/B/C.
- [diagnose_p19.py](diagnose_p19.py) — diagnostic de support, sans cible de remise.
- [p19_oof_predictions.npz](p19_oof_predictions.npz) — prédictions et décalages OOF.
- [p19_summary.json](p19_summary.json), [p19_fold_scores.csv](p19_fold_scores.csv), [p19_segment_scores.csv](p19_segment_scores.csv), [p19_auxiliary_overlap.csv](p19_auxiliary_overlap.csv) — résultats détaillés.
