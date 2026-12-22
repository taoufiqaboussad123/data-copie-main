# P25-bis — bilan scientifique

## Décision

Conserver S8 comme référence officielle Kaggle à 3,04037. La procédure de sélection Ridge atteint 3,11304 de MAE OOF contre 3,12259 pour S8. Le gain de 0,00955 reste inférieur à 0,03, avec deux plis favorables et un intervalle corrigé [−0,00870 ; +0,02780]. Aucune nouvelle configuration n’est retenue.

## Méthode

Les cinq plis externes de la graine 220319 sont alignés avec P22–P25. La parité S8 reconstruite sur le premier pli atteint 3,55e−15 d’écart maximal. Les autres plis réutilisent les OOF S8 archivées.

Les deux plis internes de chaque train externe, graine 251000 + numéro du pli, comparent les quatre alpha. Pour tenir le budget, la sélection utilise le HGB principal de la branche A sans correcteur. La prédiction externe utilise les trois branches S8 et leurs correcteurs imbriqués. Ce substitut peut manquer des interactions avec les autres branches.

L’évaluation externe complète des quatre alpha n’a été réalisée que sur le premier pli, avant l’amendement de coût. Ce pli a été réutilisé selon la nouvelle sélection interne. Les scores externes par alpha fixe sur cinq plis ne sont donc pas disponibles. Le bilan global porte sur la procédure de sélection.

## Résultats

| Alpha | MAE interne moyenne du substitut | Erreur absolue moyenne du log prix net | Variation moyenne absolue de A | Variation moyenne absolue de B |
|---:|---:|---:|---:|---:|
| 1,5 | 3,41205 | 0,15627 | 0 | 0 |
| 0,5 | 3,41378 | 0,15451 | 0,02846 | 0,00697 |
| 5 | 3,40687 | 0,16350 | 0,03492 | 0,00686 |
| 15 | 3,40955 | 0,17471 | 0,06747 | 0,01184 |

Les variations sont mesurées sur les requêtes externes par rapport à alpha 1,5, en unités logarithmiques. Une meilleure reconstruction du prix net ne prouve pas la récupération d’une valeur intrinsèque. Alpha 0,5 améliore cet indicateur sans améliorer la MAE interne moyenne du substitut.

| Pli | Alpha choisi | MAE S8 | MAE sélection |
|---:|---:|---:|---:|
| 1 | 15 | 3,34052 | 3,28902 |
| 2 | 5 | 3,09946 | 3,08382 |
| 3 | 0,5 | 3,04517 | 3,06456 |
| 4 | 1,5 | 2,94798 | 2,94798 |
| 5 | 1,5 | 3,17984 | 3,17984 |

Les choix varient fortement entre plis. Les 5 000 tirages bootstrap par vendeur donnent un intervalle du gain incluant zéro. Une seule comparaison globale complète est disponible, donc la correction de Bonferroni ne change pas cet intervalle. Les intervalles sont conditionnels aux prédictions OOF.

| Segment | Effectif | Gain de la sélection vs S8 |
|---|---:|---:|
| Modèles rares | 917 | +0,02654 |
| Professionnels | 2 043 | −0,00961 |
| Particuliers | 2 957 | +0,02279 |
| Véhicules anciens | 1 906 | +0,03268 |
| Kilométrage absent | 816 | +0,08306 |
| Négociables anciens sans kilométrage | 492 | +0,12575 |

Les segments sont descriptifs et ne justifient pas une sélection a posteriori.

## Coût et archives

La tentative interrompue est comptée pour au plus 420 secondes. La reprise a pris 459,7 secondes, soit au plus 14,7 minutes d’entraînement sur 20 autorisées. [Protocole et amendement](PROTOCOLE.md) · [Paramètres et résultats internes](run_info.json) · [Résultats](results.json) · [Segments](segments.csv) · [OOF](oof_aligned.npz).

La première tentative est conservée dans `fold_1.npz` et `progress.json`. Les OOF finales de sélection sont dans `final_fold_*.npz`. Reproduction après la première tentative avec `python -B -m research.campagne_p25bis.resume`, puis `python -B -m research.campagne_p25bis.analyze`. Les scripts refusent d’écraser les entraînements existants.
