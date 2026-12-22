# P45 · Variantes géographiques

Utiliser les cinq plis 220319 et les prédictions S9 OOF archivées. Les graines 8173 et 9029 restent hors de cette sélection. Reproduire P44 sur ces plis avec sa règle de 0,02°. Seules les remises des négociables du train de chaque pli entrent dans la correction. Même ville et vendeur différent pour les voisins. La moyenne de ville utilise les négociables du train.

Variantes fixées avant calcul

1. Distance de Haversine, rayon de 2 km, moyenne uniforme.
2. Distance en degrés de P44, rayon de 0,02°, poids exp(−distance/0,02).
3. Distance de P44, au plus 20 voisins les plus proches dans un rayon de 0,04°, poids uniformes.

Conserver le facteur 0,5 × n/(n+5), les bornes [0,100] et les prix fermes inchangés. Pour les poids de proximité, n est le nombre de voisins. Les égalités de distance sont départagées par l’ordre des lignes du train. Si chaque variante gagne sur P44 en moyenne et sur au moins quatre plis, évaluer aussi leur combinaison avec Haversine, poids exp(−distance/2 km), au plus 20 voisins et rayon maximal de 4 km. Aucun réglage supplémentaire.

Rapporter MAE, gains par pli, segments et intervalles bootstrap appariés par vendeur, 5 000 tirages. Les intervalles sont exploratoires et conditionnels aux prédictions. Les données de développement ont déjà servi à sélectionner P44. Limiter le processus à la moitié des CPU accessibles.
