# P32 · synthèse pédagogique

CatBoost sait utiliser directement les catégories, comme les marques et les modèles. Sur ces données, cela améliore légèrement son résultat par rapport à l’encodage OneHot, mais la MAE reste supérieure à celle de S9.

Ajouter explicitement le prix net estimé améliore un peu les résultats. Le meilleur mélange CatBoost atteint 3,11705 contre 3,09992 pour S9. Une corrélation imparfaite entre deux modèles peut aider un mélange, mais elle ne suffit pas si le modèle ajouté fait davantage d’erreurs.

Le pilote n’a pas justifié le correcteur résiduel. Nous conservons S9. Les deux passages ont utilisé les mêmes plis déjà explorés et ne fournissent aucune confirmation indépendante. [Bilan détaillé](BILAN.md).
