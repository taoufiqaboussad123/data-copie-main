# P86-bis — Bilan du pilote Laplace

## Décision

Conserver S11 et S12. Sur le seul pli externe de développement, le mélange fixé T4 dégrade S12 de 0,05420 point. Les deux experts ne dépassent pas l'expert unique. Ne pas lancer les autres plis sur cette base.

| Variante | MAE globale, n = 1 000 | Anciens négociables sans km, n = 96 |
|---|---:|---:|
| T0 S11 | 3,20976 | 7,02434 |
| T1 S12 | **3,14335** | **6,94735** |
| T2 Laplace unique | 3,66780 | 7,72292 |
| T3 deux experts | 3,67630 | 7,59792 |
| T4 75 % S12 + 25 % T3 | 3,19754 | 7,01590 |
| T3 sans âge dans la porte | 3,63500 | 7,40208 |

Le gain est la MAE du témoin moins celle du candidat. T3 contre T2 vaut −0,00850, IC corrigé [−0,09806 ; 0,08281]. T4 contre S12 vaut −0,05420, IC [−0,11857 ; 0,00897]. Les intervalles bootstrap appariés par vendeur sont conditionnels aux prédictions du pli, avec 4 000 tirages et correction Bonferroni pour cinq contrastes. Ils ne couvrent pas l'incertitude de toute la recherche.

## Âge et complémentarité

La porte avec âge est moins bonne que la porte sans âge de 0,04130 point sur le pli externe, IC du gain [−0,08868 ; −0,00065]. L'âge reste dans les experts et les autres variables peuvent le refléter. La corrélation des résidus T3/S12 vaut 0,8523, avec 19,5 % de signes différents. Cette diversité ne suffit pas à rendre le mélange utile.

Les trois sous-plis internes donnent une MAE OOF de 3,56963 pour l'expert unique, 3,53980 pour deux experts et 3,54545 sans âge dans la porte. Ces résultats internes ne constituent pas une confirmation face à S12. L'évaluation externe par tranche de S12 est descriptive. S12 n'est pas une entrée des experts. Le pilote ne démontre donc pas un apport conditionnel de l'âge au-delà de S12.

## Stabilité et limites numériques

Sur le train externe, les échelles de la mixture sont 2,64 et 3,88 points. Les échelles des trois sous-plis vont approximativement de 2,52 à 2,80 pour le premier expert et de 3,44 à 3,95 pour le second. Sur les mêmes requêtes externes, l'écart-type moyen des poids de porte entre ajustements internes vaut 0,0185 et celui des localisations 1,8864 point. Les étiquettes sont ordonnées par localisation moyenne.

**Les optimisations de mélange atteignent la limite de 350 itérations.** Les deux initialisations et l'ablation n'ont pas déclaré de convergence dans les ajustements rapportés. Trois ajustements internes de l'expert unique atteignent aussi cette limite. Les résultats décrivent les solutions obtenues sous ce budget, avec une incertitude numérique supplémentaire. Ne pas interpréter les experts comme deux populations établies.

## Validation

Pli 1 de la graine 220319, témoins historiques alignés par identifiant et indices. Les trois sous-plis 860861 reconstruisent prétraitement et modèles sur leur seul apprentissage. La sélection entre initialisations utilise uniquement l'objectif pénalisé d'apprentissage. Le pli externe est masqué à la prédiction. Le contrôle directionnel du gradient, la monotonie et la normalisation des CDF passent. Les paramètres, poids et règles sont figés dans [PROTOCOLE.md](PROTOCOLE.md).

Le calcul a pris environ 6,9 secondes, avec affinité CPU limitée à la moitié des processeurs disponibles et bibliothèques numériques à un fil. Aucun autre pli externe, aucune soumission ni opération Git. Les partitions réservées et S11/S12 sont préservées.

[Résultats](results.json) · [Prédictions](pilot.npz) · [Code](run.py)
