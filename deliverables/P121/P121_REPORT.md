# P121 — Apprentissage direct CDF riche, historique
20 décembre 2026.
Même deux pilotes historiques que P118. Modèle P116 transposé au design riche de l'expert P99 (C/M/transfert/G/hedonic + contexte P110). Seuil absolu log1p(t), rang brut P110 et seuil relatif au proxy P95 contraints croissants. Même 180 itérations, profondeur 4, 15 feuilles, L2 15, taille de feuille 200, poids d'intégration et focus près du rang .5. P110 véritable crossfit interne; les features de référence historiques héritent de dépendances non entièrement imbriquées. P98/P104 ne sont pas des colonnes du nouveau fit. CDF complète 449 points et médiane. Les anciens experts ne sont pas réentraînés dans l'intervention gelée.

| Modèle | MAE pilotes | Contrôle | Gain |
|---|---:|---:|---:|
| P121 direct | 2.759471 | P99 expert 2.728267 | -.031204 |
| P121 direct | 2.759471 | P104T 2.600324 | -.159147 |
| P99 substitution | 2.646565 | P99 2.648747 | +.002182 |
| P104T intervention gelée | 2.596579 | P104T 2.600324 | +.003745 |
| P104T/P121 blend point 50/50 | 2.628061 | P104T 2.600324 | -.027737 |

IC vendeur du gain intervention gelée [-.011406,.017261], un seed perd. Pas d'extension ni de promotion.

## Budget erreur P104
Sur 5000 observations uniques, erreur absolue moyennée sur les deux seeds complets. Cinq catégories disjointes. Les négociables km connu comptent 3160 annonces et 56.62% de l'erreur totale; négociables km manquant 634 et 26.36%. Les deux groupes connus représentent la priorité par volume. Une réduction de 10% des erreurs dans le groupe particulier négociable km connu représenterait .092806 MAE **historique**, toutes choses égales. La colonne local_reduction_to_bridge_public_gap est une illustration arithmétique d'une différence publique historique, pas une prévision ni un résultat expérimental.
