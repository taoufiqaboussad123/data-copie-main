# P24 · boosting robuste et encodage hiérarchique

## Préenregistrement

S8 reste la référence publique à 3,04037. P22 et P23 restent archivées. Utiliser exclusivement les données officielles. Aucune soumission, opération Git ou P25. Les graines 8173 et 9029 restent réservées.

## Configurations

Le boosting alternatif prédit directement la remise des annonces négociables avec LightGBM. Les prix fermes reçoivent zéro. Les entrées économiques A/B de S8 et le prix de marché sont reconstruits hors pli. Cette branche remplace l’ensemble S8 comme prédicteur alternatif, sans correcteur résiduel. Les six variantes croisent la perte absolue native, la perte lissée δ=0,5 et δ=2, avec deux encodages. L’encodage témoin est l’imputation et le one-hot S8, fréquence minimale 10. L’encodage hiérarchique ajoute des médianes de cible rétrécies vers le groupe parent, force 20, calculées hors pli. Il conserve les mêmes entrées one-hot.

La variante prioritaire fixée avant calcul est `smooth2_te`. Son mélange avec S8 est fixé à 50/50. Aucun poids n’est appris. Toutes les variantes utilisent les mêmes hyperparamètres hors perte et encodage, avec 250 arbres, taux 0,04, minimum 25 lignes par feuille, L2=3, sous-échantillonnage 0,85 à chaque arbre, colonnes 0,9 et mise à jour maximale 2 points. Initialisation à la médiane de l’apprentissage. Les graines sont fixées dans le code.

La perte lissée est `sqrt(r²+δ²)-δ`, avec `r=prédiction−cible`. Son gradient est `r/sqrt(r²+δ²)` et sa courbure `δ²/(r²+δ²)^(3/2)`. Vérifier les dérivées analytiquement et par différences finies avant l’entraînement.

## Validation

Réutiliser les cinq plis externes 220319 de P22/P23 et l’OOF S8 de P22. Dans chaque apprentissage externe, choisir 7 ou 15 feuilles pour chaque variante par trois plis internes appariés. Recalculer les auxiliaires A/B, le marché, les transformations et les encodages dans chaque sous-apprentissage. Les médianes encodées des lignes d’apprentissage sont calculées hors pli. Départager les égalités en faveur de 7 feuilles. Réentraîner sur le train externe et prédire son pli tenu à l’écart. Une répétition à graine différente de la variante prioritaire mesure la stabilité, sans sélection supplémentaire.

Rapporter MAE, plis, segments rares, vendeurs, anciens et km absents. Comparer aussi aux OOF P22 partagé et mélange pour les corrélations de résidus. Bootstrap apparié par vendeur, 5 000 tirages, graine 240320, intervalles simultanés max-|t| des sept contrastes contre S8 et des sept contrastes d’ablation prédéfinis. Retenir seulement un gain ≥0,03, au moins 4/5 plis favorables et une borne basse corrigée positive. Budget total de calcul 30 minutes. Conserver tous les résultats négatifs.
