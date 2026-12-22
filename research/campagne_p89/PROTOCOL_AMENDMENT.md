# P89 — Amendement du protocole symbolique

**Raison, découverte après le pilote v1 :** une comparaison segmentaire des prédictions v1 montre que le script mettait `price_firm=1` à zéro par construction. Or l'audit P88 ne dit pas que T4 prédit zéro sur ces annonces; il indique seulement que S11/T3/T4 donnent des prédictions identiques sur ce segment. Le prix ferme est donc une variable observée, pas une règle qui fixe la cible.

**Correction avant toute version supplémentaire :** v2 ajoute le prédicteur binaire original `price_firm` à la bibliothèque symbolique, conserve toutes les expressions et transformations v1, entraîne la régression quantile sur toutes les annonces et produit les prédictions de tous les plis sans forcer de valeur. Les plis externes, vendeurs GroupKFold internes, grille alpha, métrique et seeds ne changent pas. Aucun autre terme ne sera ajouté.

La v1 et ses sorties sont conservées sous `pilot_v1/`. La v1 n'est pas considérée comme un test valide de la comparaison générale à T4. La v2 est conduite après avoir vu le résultat v1 et le diagnostic de segment : elle est **exploratoire et post-découverte**, même si la correction est déterminée par un défaut de protocole plutôt que par un gain observé. Aucun score v2 ne sera présenté comme confirmation indépendante et aucun retuning ne suivra.
