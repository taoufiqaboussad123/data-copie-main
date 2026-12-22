# P83-bis — Pilote de recalibration géographique des PIT

## Résultat

Sur le seul pli externe 1 de 220319, T4 atteint 3,14335 contre 3,20976 pour S11, soit un gain de 0,06641. Le résultat est exploratoire. Il ne valide pas une amélioration sur les cinq plis ou sur Kaggle. Aucun autre pli n’a été lancé.

| Variante | MAE | Gain contre S11 |
|---|---:|---:|
| T0 · S11 historique | 3,20976 | — |
| T1 · médiane P22 | 3,29068 | −0,08093 |
| T2 · calibration globale P22 | 3,32736 | −0,11761 |
| T3 · calibration locale P22 | 3,17137 | +0,03838 |
| T4 · 50 % S11 + 50 % T3 | 3,14335 | +0,06641 |

T1 conserve P22 partagé sur les prix fermes. T2, T3 et T4 conservent S11 sur ces prix. La comparaison T2/T3 isole donc la géographie avec la même règle pour les prix fermes.

## Méthode

Le train externe de 4 000 lignes a été divisé en trois sous-plis. P22 a produit les distributions des lignes internes sans leurs propres cibles et sans aucune cible du pli externe. Les probabilités de 0 et 0,3 sont combinées avec neuf quantiles de queue interpolés. Il s’agit d’une approximation de la CDF. Le PIT est randomisé entre les limites gauche et droite de cette CDF, y compris sur les masses. Les distributions externes brutes proviennent de P28. Leurs médianes concordent avec P22 à 7,11 × 10⁻¹⁵ près.

Le niveau global est le médian des PIT internes négociables, soit 0,50221. Le niveau local utilise jusqu’à vingt voisins de même ville et d’un autre vendeur à moins de 0,04°, avec cinq unités de poids global. Le poids du mélange T4 est fixé à 50/50. Les paramètres ne sont pas choisis sur le pli externe.

Le calcul a pris 33,9 s, avec une affinité de 11 processeurs logiques, soit au plus la moitié des processeurs accessibles. Le processus était surveillé et limité à 1 100 s. Il y a 753 annonces négociables dans le pli, toutes avec au moins un voisin admissible.

## Comparaisons appariées

Les intervalles ci-dessous sont des intervalles descriptifs à 95 %, par bootstrap vendeur à 2 000 tirages, sans correction de multiplicité. Un gain positif signifie une réduction de MAE.

| Comparaison | Gain | IC 95 % |
|---|---:|---|
| T3 contre T2 | +0,15599 | [0,03800 ; 0,27454] |
| T3 contre S11 | +0,03838 | [−0,07108 ; 0,14997] |
| T4 contre S11 | +0,06641 | [0,00836 ; 0,12435] |
| T4 contre mélange 50/50 S11/T2 | +0,07892 | [0,02323 ; 0,14227] |

Le dernier contraste indique un apport local dans ce mélange sur ce pli. Il ne prouve pas que la correction géographique existante est insuffisante sur d’autres données.

## Segments

| Segment | n | S11 | T3 | T4 |
|---|---:|---:|---:|---:|
| Négociables | 753 | 3,49597 | 3,44500 | 3,40777 |
| Prix fermes | 247 | 2,33722 | 2,33722 | 2,33722 |
| Anciens négociables sans km | 96 | 7,02434 | 6,98872 | 6,94735 |
| Km absent | 197 | 5,38270 | 5,37273 | 5,33386 |
| Dealer | 401 | 2,72296 | 2,61218 | 2,63032 |
| Private | 599 | 3,53564 | 3,54573 | 3,48679 |

Les anciens sont définis par une année ≤ 2011, avec km manquant. Ces segments se recouvrent.

## Contrôle négatif et limites

Après 99 permutations des coordonnées des annonces internes au sein de chaque ville, le gain moyen T3 contre T2 vaut −0,08961, avec un intervalle central [−0,15470 ; −0,02562]. Le gain observé vaut +0,15599. Le rang empirique unilatéral donne p = 0,01. Le contrôle détruit aussi la relation entre position et autres caractéristiques au sein des villes. Il ne constitue pas un test causal.

L’intervalle bootstrap conditionne sur les modèles ajustés et ne mesure pas l’incertitude d’apprentissage. Un seul pli, des essais antérieurs sur ces mêmes partitions, la randomisation des PIT et la CDF interpolée limitent la portée du résultat. S11 ne fournit pas sa propre distribution, ce qui empêche une comparaison directe de PIT de S11.

## Suite proposée

Conserver T4 comme candidat exploratoire et demander une autorisation pour les quatre autres plis. Garder les paramètres figés, mesurer les gains appariés et vérifier la sensibilité à la randomisation des PIT. Aucun candidat n’est promu à ce stade.

Les résultats détaillés sont dans [results.json](results.json) et les prédictions dans [pilot.npz](pilot.npz). Le [protocole](PROTOCOLE.md) et le [script](pilote.py) permettent de reproduire le pilote. S11 et les partitions de confirmation ont été préservés. Aucune soumission ni opération Git.
