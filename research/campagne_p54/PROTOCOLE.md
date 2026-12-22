# P54 · Distribution locale des concessions

## Préenregistrement

P52 n’a pas de campagne archivée identifiée. P53 est clôturée sans promotion. S11 reste la référence. Les graines de confirmation 8173 et 9029 sont exclues.

P51 suggérait une dépendance spatiale des petites concessions. P42 apprenait des seuils globaux, P45/S11 utilise une moyenne locale des remises, P53 une médiane locale de résidus. P54 examine la distribution empirique des remises voisines et sa contribution à la décision médiane.

Utiliser les cinq plis 220319 et les prédictions S11 archivées de ces mêmes plis. Pour chaque annonce négociable, construire dans le seul train externe une distribution de ville des négociables d’autres vendeurs. Les voisins sont ceux de la même ville et d’un autre vendeur à moins de 0,04°, au plus vingt, avec le départage stable de S11. En l’absence de voisins, conserver S11. Les prix fermes restent inchangés.

La distribution locale régularisée est un mélange de la distribution empirique des voisins et de la ville, avec poids local n/(n+5). Les masses à 0, ≤0,3 et ≥15 %, et les quantiles 0,1/0,25/0,5/0,75/0,9 sont enregistrés. Pour ancrer la décision sur S11, placer sa prédiction b au rang u = milieu de [F_ville(b−), F_ville(b)]. Appliquer b + 0,5 × [Q_mélange(u) − Q_ville(u)], borné entre 0 et 100. Les quantiles sont les inverses empiriques à gauche. Cette règle est une approximation de transport de quantiles, avec effets possibles des masses ponctuelles. Aucun coefficient n’est optimisé.

Comparer la MAE à S11, par pli et par segment. Comparer aussi les scores de Brier des probabilités locales régularisées à celles de ville, et la perte quantile locale à celle de ville. Bootstrap apparié par vendeur à 5 000 tirages pour les gains de MAE. Les intervalles sont exploratoires. Les métriques de distribution sont descriptives et ne sont pas des probabilités produites par S11.

Le premier pli sert de pilote de coût et de contrôle de parité. Continuer sans modifier la règle si le calcul respecte le plafond total de 600 secondes. Aucun entraînement de modèle n’est nécessaire. Utiliser uniquement les données officielles, sans messages ni partitions réservées.
