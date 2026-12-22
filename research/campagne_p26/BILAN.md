# P26 — complémentarité des OOF

## Décision

Le mélange 50 % S8, 25 % P22 partagé et 25 % P25-bis sélectionné est le meilleur des mélanges prévus sur ces plis. Sa MAE est de 3,09403, soit un gain de 0,02856 sur S8. Les cinq plis sont favorables et l’intervalle corrigé est positif. Le gain reste légèrement sous le seuil de 0,03. Recommander ce mélange pour une confirmation indépendante si elle est autorisée. S8 reste la référence Kaggle à 3,04037.

## Comparaison

| Mélange | MAE OOF | Gain vs S8 | Plis favorables | IC 95 % corrigé du gain |
|---|---:|---:|---:|---|
| S8 | 3,12259 | — | — | — |
| 50 % S8 / 50 % P22 partagé | 3,10272 | +0,01987 | 2/5 | [−0,02099 ; +0,06073] |
| 50 % S8 / 50 % P25 | 3,11627 | +0,00632 | 3/5 | [−0,00404 ; +0,01668] |
| 50 % S8 / 25 % P22 / 25 % P25 | 3,09638 | +0,02622 | 5/5 | [+0,00485 ; +0,04759] |
| Trois poids égaux | 3,09456 | +0,02803 | 5/5 | [−0,00043 ; +0,05650] |
| 50 % S8 / 25 % P22 / 25 % P25-bis | 3,09403 | +0,02856 | 5/5 | [+0,00640 ; +0,05073] |

P22 désigne sa branche partagée. P25 désigne sa capacité optimisée, sans mélange préalable. P25-bis désigne la procédure à alpha choisi dans chaque train externe. Les poids ont été fixés avant l’analyse. Aucun poids n’a été ajusté sur ces OOF.

Pour le meilleur mélange, les gains par pli sont +0,07493, +0,01107, +0,03502, +0,00708 et +0,01473. La corrélation des résidus de S8 avec P22 partagé est de 0,9211, avec P25 de 0,9956 et avec P25-bis de 0,9915. P22 apporte une diversité plus importante. Une corrélation faible ne garantit pas à elle seule un gain de MAE.

| Segment du meilleur mélange | Effectif | Gain vs S8 |
|---|---:|---:|
| Professionnels | 2 043 | +0,01120 |
| Particuliers | 2 957 | +0,04056 |
| Négociables | 3 794 | +0,03538 |
| Véhicules anciens | 1 906 | +0,04103 |
| Kilométrage absent | 816 | +0,08699 |
| Négociables anciens sans kilométrage | 492 | +0,09100 |

Les segments sont descriptifs. Le bootstrap apparié rééchantillonne les vendeurs 5 000 fois, graine 260320, avec correction de Bonferroni pour cinq contrastes. Les intervalles utilisent une approximation normale à partir de l’écart-type bootstrap.

## Limites et reproductibilité

Les plis 220319 ont déjà servi à plusieurs campagnes. Les résultats sont exploratoires, sans confirmation indépendante. Les intervalles conditionnels aux OOF ne corrigent pas l’ensemble des choix de recherche historiques. Le meilleur gain reste inférieur au seuil pratique de 0,03.

Les indices et les prédictions S8 ont été vérifiés lors de l’assemblage. Aucun entraînement supplémentaire n’a été lancé. [Protocole préenregistré](../campagne_p25bis/PROTOCOLE.md) · [Résultats complets](results.json) · [Segments](segments.csv) · [OOF](oof_aligned.npz).

Reproduction avec `python -B -m research.campagne_p26.analyze`. Le calcul a pris quelques secondes, sous le budget de cinq minutes. Les partitions 8173 et 9029 restent réservées. Aucun envoi Kaggle ni opération Git.
