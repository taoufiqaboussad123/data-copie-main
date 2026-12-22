# P48 · Structure spatiale des villes

Plis de développement 220319 uniquement. S11 est reconstruit avec la règle P45 à partir de S9 OOF. Les graines de confirmation et S11 historique restent préservés.

P7 étudiait des coordonnées et des modèles locaux. P43 avait mesuré des rangs radiaux par ville et testé une correction de voisinage. P45 a retenu le voisinage adaptatif. P48 teste des corrections supplémentaires fondées sur des zones calculées dans le train de chaque pli.

Dans chaque ville, sur les négociables du train, calculer le centre médian des coordonnées et les quartiles de distance à ce centre. Pour la densité, compter les annonces à moins de 0,02° de chaque référence en excluant son vendeur. Construire les quartiles de ces comptes dans le train. Les requêtes sont affectées aux mêmes classes. Les moyennes de remise par ville et classe sont rétrécies vers la moyenne de ville avec 20 observations fictives.

Comparer deux variantes fixes, zones radiales et densité. Ajouter à S11 `0,25 × 5/(n+5) × (m_classe − M_ville)`, où n est le nombre de voisins adaptatifs S11. Borner à [0,100]. Les prix fermes conservent S11. Les classes sont propres à chaque ville. Comparer à S11 et S9, rapporter les gains par pli et par ville, avec 5 000 tirages bootstrap vendeur. Les résultats restent exploratoires. Aucun réglage supplémentaire. CPU limité à la moitié des processeurs accessibles, budget maximal 10 minutes.
