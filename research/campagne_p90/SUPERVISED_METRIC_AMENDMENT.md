# P90 — Amendement exploratoire métrique supervisée

Le diagnostic classique initial satisfait une propriété de structure locale (il bat les voisins aléatoires et améliore Brier sur les masses) mais échoue très largement contre T4 (meilleur MAE local 4,154 vs 2,945). Selon la règle initiale, la campagne lourde est arrêtée. Pour répondre néanmoins à la question centrale « une métrique supervisée améliore-t-elle la géométrie classique? », un dépistage de petite capacité est exécuté comme **analyse secondaire post-découverte**. Il ne peut pas devenir une confirmation indépendante.

- Objectif A : ajuster sur 30 000 paires aléatoires de vendeurs différents, prises seulement dans le train autorisé, une régression L2 fortement régularisée, poids non négatifs sur le simplex, de la différence continue `abs(discount_i-discount_j)` par les dissimilarités au carré prix log/âge/km/manquant, make/model/city/seller-type/fuel/gearbox/price-firm. Pas de classes arbitraires de cible.
- Objectif B : CV vendeur interne choisit parmi 13 métriques positives fortement rétrécies vers poids égaux (1 égale + 12 perturbations aléatoires prédéfinies autour de l'égale) en minimisant la MAE du quantile local empirique pondéré. C'est une optimisation discrète de la perte finale, pas un gradient différentiable.
- Les deux métriques utilisent un noyau gaussien adaptatif k=35, h=d35, fixé sans tuning additionnel. Les prétraitements sont fit dans chaque train intérieur/externe. Même vendeur exclu du bank.
- Cinq plis P83 seed 84471613; OOF T4 apparié; aucun réglage sur le pli externe. Toute analyse de ces plis réutilisés est post-découverte et exploratoire. Une défaite >0,03 ou un résultat instable arrête la métrique; aucun arbre honnête, stacking ou résidu ne suivra dans P90.

Cette annexe remplace le « aucun objectif A/B entraîné » du rapport initial. L'arrêt des campagnes plus coûteuses reste en vigueur.
