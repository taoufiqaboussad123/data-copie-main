# Diagnostic exploratoire des signaux de S8

## Résultat

Les contrôles rapides n’ont pas trouvé de gain démontré proche des 0,30 à 0,49 point séparant S8 des équipes visibles en tête. Ils n’identifient pas les méthodes de ces équipes. S8 et ses fichiers restent inchangés.

## Signaux examinés

- [Arrondis, options, horaires et complétude](screen.json) — 12 familles comparées à une calibration grossière des prédictions. Aucun gain notable. La régularisation forte ramène souvent les corrections à zéro, ce qui limite la puissance du dépistage.
- [Historique signé des vendeurs](seller_history.json) — La correction médiane rétrécie vers zéro dégrade la MAE de 3,15345 à 3,17320. Les vendeurs connus représentent 1 175 des 3 000 lignes test. Le gain est négatif sur les cinq plis.
- [Arrondi et agrégation](discrete_aggregation.json) — Arrondir S8 à 0,1 ou 0,3 point donne respectivement +0,00063 et +0,00119 de gain exploratoire. Les intervalles simultanés incluent zéro. La médiane des trois branches perd 0,01430.
- [Association conditionnelle des signes](conditional_signs.json) — Parmi 130 caractéristiques examinées sur les 3 794 annonces négociables, le nombre de photos présente l’association la plus nette avec le signe du résidu après stratification grossière par prédiction, type de vendeur et absence de km. L’association ne mesure pas un gain de MAE.
- [Calibration quantile avec photos](photo_calibration.json) — Aucun gain contre le contrôle sur S8 et P12 avec la régularisation fixée. La correction est souvent nulle.
- [Sensibilité à une pente photo](photo_direction.json) — Une pente fixe de −0,1 point par photo, centrée par type de vendeur, donne +0,00495 sur S8. L’intervalle simultané à 95 % vaut [−0,00084 ; +0,01075]. Une pente de −0,3 dégrade la MAE de 0,01259. Le signal a été choisi après examen des mêmes données, ce qui limite l’interprétation.

## Limites

Les prédictions de base sont les archives hors pli de développement 170319 et 947123. Pour les calibrations secondaires, les modèles de base des autres plis ont pu être entraînés avec les cibles du pli évalué. Les résultats sont donc exploratoires. Les intervalles conditionnent sur les prédictions archivées et ne couvrent pas l’incertitude du réentraînement ni toute la sélection historique.

La colonne `n_messages` est absente de tout le test et exclue des prédicteurs. Les premiers scores ne permettent pas d’attribuer aux autres équipes une méthode ou un accès particulier.

## Reproduction

Exécuter chaque script Python de ce répertoire depuis la racine avec l’environnement du projet. Ils écrivent uniquement les rapports JSON de ce répertoire. Aucune soumission, aucun accès aux partitions réservées 8173/9029 et aucune opération Git.
