# P49 · Signal temporel

**Conserver S11**, référence Kaggle à 2,90427. P48 est archivée sans promotion de ses corrections spatiales. P49 ne met pas en évidence de gain temporel robuste sur S11.

| Variante | MAE OOF | Gain sur S11 | Plis où le diagnostic retient la variante |
|---|---:|---:|---:|
| S11 | 2,99084 | — | — |
| Mois et ville–vendeur | 2,99084 | 0 | 0/5 |
| Jour et ville–vendeur | 2,99007 | +0,00077 | 1/5 |
| Heure et ville–vendeur | 2,99084 | 0 | 0/5 |
| Proximité géographique et temporelle | 2,99084 | 0 | 0/5 |

La variante jour est appliquée au seul pli 4. Son intervalle bootstrap vendeur à 95 % vaut [−0,00065 ; +0,00222]. Le gain est incertain et dépend d’un pli. Les autres variantes reviennent à S11 dans tous les plis selon la règle de sélection interne.

## Diagnostic

Les gains internes moyens sur les cinq trains valent −0,00462 pour le mois, −0,00056 pour le jour, −0,00436 pour l’heure et −0,00625 pour le voisinage temporel. Ces valeurs décrivent les écrans internes, dont les observations se recouvrent. Le diagnostic croise ville et type de vendeur avec chaque variable temporelle. Les profils détaillés par ville et type de vendeur sont enregistrés dans le fichier CSV.

P37 avait étudié les associations marginales du mois et du jour. P41 avait examiné l’ordre des mois chez les vendeurs, avec des limites liées à l’absence d’année de publication. P15 incluait déjà ces champs dans sa politique. Le test P49 ajoute une sélection interne et une pondération temporelle des voisins géographiques.

## Séparation et limites

Chaque train externe possède son propre diagnostic interne à trois plis. Les statistiques de ville, vendeur, temps et voisinage sont calculées dans les trains correspondants. Les cibles externes sont masquées pendant la prédiction. Les prix fermes restent ceux de S11. Les graines réservées n’ont pas été consultées.

Les codes de jour sont traités comme des catégories. Les heures sont regroupées par quatre heures. Le mois seul ne permet pas une validation chronologique complète. Les intervalles bootstrap sont conditionnels aux prédictions et les plis ont déjà servi à de nombreuses explorations.

[Protocole](PROTOCOLE.md) · [Résultats et diagnostics](results.json) · [Profils](profiles.csv) · [Prédictions](oof_aligned.npz) · [Code](run.py).
