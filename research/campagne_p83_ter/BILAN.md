# P83-ter — Confirmation sur cinq plis

## Décision

T4 satisfait le critère préenregistré. Sa MAE OOF est 2,95065 contre 2,99084 pour S11. Le gain moyen est 0,04019 point, avec quatre plis favorables sur cinq. L’intervalle bootstrap vendeur corrigé est [0,00481 ; 0,07522]. Le cinquième pli perd 0,01746 point.

Cette confirmation porte sur les plis de développement déjà explorés. Elle ne mesure pas une performance Kaggle et ne remplace pas une confirmation indépendante. S11 reste la référence officielle.

## Comparaisons

| Variante | MAE | Gain sur S11 | Plis favorables |
|---|---:|---:|---:|
| S11 | 2,99084 | — | — |
| P22 brut | 3,18180 | −0,19096 | 0/5 |
| T2, calibration globale | 3,18614 | −0,19530 | 0/5 |
| T3, calibration locale | 3,00877 | −0,01793 | 2/5 |
| T4, mélange 50/50 | 2,95065 | +0,04019 | 4/5 |

Les gains T4 par pli sont +0,06641, +0,03350, +0,07452, +0,04400 et −0,01746. T3 bat T2 sur cinq plis, avec un gain moyen de 0,17737 et un intervalle corrigé [0,09931 ; 0,25919]. T4 bat le mélange 50/50 S11/T2 de 0,09583 [0,05706 ; 0,13865]. T3 seul reste légèrement moins bon que S11.

## Segments

| Segment | n | S11 | T3 | T4 |
|---|---:|---:|---:|---:|
| Négociables | 3 794 | 3,30482 | 3,32845 | 3,25186 |
| Prix fermes | 1 206 | 2,00307 | 2,00307 | 2,00307 |
| Anciens négociables sans km | 492 | 6,35596 | 6,46725 | 6,32844 |
| Km absent | 816 | 5,51447 | 5,57935 | 5,47749 |
| Km présent | 4 184 | 2,49866 | 2,50743 | 2,45784 |
| Dealer | 2 043 | 2,48099 | 2,49824 | 2,44731 |
| Private | 2 957 | 3,34310 | 3,36150 | 3,29841 |

Les résidus signés de T3 et S11 ont une corrélation de 0,9313 sur toutes les annonces et 0,9029 sur les négociables. Sur ces derniers, 11,25 % des résidus ont des signes opposés. La complémentarité est utile au mélange, même si T3 seul ne dépasse pas S11.

## Contrôles

Le premier pli est réutilisé et reproduit à moins de 10⁻⁹ près. Les quatre autres reconstruisent P22 et les PIT dans trois sous-plis de chaque train externe. La parité des médianes P22 historiques est inférieure à 8 × 10⁻¹⁵ sur les cinq plis. Les statistiques des voisins excluent le pli externe et les vendeurs identiques. Les paramètres et le poids restent ceux du manifeste.

Sur 99 permutations des coordonnées par ville et pli, le gain T3 contre T2 vaut −0,07550 en moyenne, avec un intervalle central [−0,11015 ; −0,04516]. Le gain observé est +0,17737 et le rang empirique unilatéral vaut 0,01. Le contrôle conserve les villes et détruit les associations spatiales plus fines.

Les intervalles utilisent 5 000 tirages bootstrap appariés par vendeur et une correction de Bonferroni pour sept contrastes. Ils conditionnent sur les prédictions produites et ne couvrent pas toute l’incertitude de sélection historique. La CDF P22 est interpolée à partir de neuf quantiles, avec randomisation des masses. Les plis de confirmation 8173 et 9029 sont préservés.

Le processus a pris environ 188 secondes avec une affinité de 11 processeurs logiques, au plus 50 % des processeurs accessibles. Le budget de 550 secondes du processus a été respecté.

## Suite

T4 est un candidat local prometteur à confirmer indépendamment avant toute promotion. Aucun fichier S11 n’a été modifié. Aucune soumission Kaggle ni opération Git.

[Manifeste](MANIFESTE.md) · [Résultats](results.json) · [Code](run.py) · Prédictions et contrôles dans les cinq fichiers `fold_*.npz`.
