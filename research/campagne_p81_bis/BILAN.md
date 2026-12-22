# P81-bis — Bilan du pilote

## Décision

Ne pas étendre cette configuration aux autres plis. La FM de rang 2 améliore le modèle additif de rang 0, mais le mélange fixé dégrade S12 sur le seul pli étudié. S11 et S12 restent préservés.

| Variante | MAE sur 1 000 annonces |
|---|---:|
| T0 · S11 | 3,20976 |
| T1 · S12 | 3,14335 |
| T2 · rang 0 | 4,22989 |
| T3 · rang 2 | 4,04700 |
| T4 · 75 % S12 + 25 % T3 | 3,27174 |
| Rang 2, seconde initialisation | 4,03665 |

T3 gagne 0,18289 point contre T2, intervalle corrigé [0,06840 ; 0,30040]. T4 perd 0,12839 point contre S12, intervalle du gain [−0,19189 ; −0,06785]. Les intervalles bootstrap vendeur utilisent 5 000 tirages avec correction de Bonferroni sur cinq contrastes. Ils sont conditionnels aux prédictions de ce seul pli.

## Segments

| Segment | n | S12 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|---:|
| Négociables | 753 | 3,40777 | 4,64438 | 4,51389 | 3,55540 |
| Prix fermes | 247 | 2,33722 | 2,96628 | 2,62365 | 2,40696 |
| Anciens négociables sans km | 96 | 6,94735 | 8,20393 | 7,82319 | 7,03863 |
| Modèle rare ou inconnu | 318 | 3,22108 | 4,46539 | 4,32366 | 3,41803 |
| Modèle inconnu | 23 | 5,45687 | 5,08622 | 5,96806 | 5,39176 |
| Modèle × version inconnu | 581 | 3,31838 | 4,21889 | 4,07480 | 3,40396 |
| Modèle × ville inconnu | 271 | 3,87179 | 4,80667 | 4,73602 | 4,01390 |

Les groupes inconnus sont définis par rapport au train externe. Les 23 modèles inconnus forment un petit groupe. Les gains ponctuels n’établissent pas une amélioration stable.

## Sensibilité et complémentarité

Les deux initialisations de rang 2 donnent des MAE séparées de 0,01035 point et des prédictions différant de 0,17250 point en moyenne absolue. La corrélation des résidus T3/S12 vaut 0,8447 et 14 % des signes sont opposés. Cette diversité ne suffit pas à améliorer le mélange fixé.

## Méthode et limites

Les variables sont identiques pour T2 et T3. Les échelles, regroupements et références de prix sont calculés dans les apprentissages internes appropriés. Le prix de référence d’une ligne d’apprentissage exclut cette ligne. Les époques sont choisies sur trois sous-plis internes. Les deux rangs ont retenu 300 époques, la limite de la grille. Le gradient analytique a été contrôlé par différences finies, erreur maximale 7,84 × 10⁻¹¹.

La limite d’époques atteinte laisse une incertitude sur la convergence. Le pilote ne mesure pas le potentiel d’une autre régularisation ou d’une autre architecture. Aucun réglage n’a été effectué après lecture du pli externe.

[Protocole](PROTOCOLE.md) · [Résultats et courbes internes](results.json) · [Prédictions](pilot.npz) · [Code](run.py)

Le calcul a pris environ 1,6 s, avec affinité CPU limitée à 11 processeurs logiques. Aucun rang 4, aucune soumission Kaggle ni opération Git.
