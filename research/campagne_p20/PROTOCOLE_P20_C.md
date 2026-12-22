# P20-C · régression quantile à noyau de faible rang

Préenregistrement du 15 décembre 2026. P12 reste la référence locale et S7 la référence Kaggle. Le protocole utilise uniquement `train.csv` officiel.

## Hypothèse et configurations

Une régression médiane sur une représentation non linéaire à faible rang peut compléter les arbres de S5. Les quatre configurations sont S5 sans correction résiduelle, le modèle à noyau seul, P12 figé et le mélange fixe 50/50 de P12 et du noyau.

Le noyau utilise les variables économiques de S5, dont les écarts de prix de marché et de prix net. Les numériques sont imputées par la médiane avec indicateurs de manque et standardisées. Les catégories sont encodées en one hot, avec regroupement des modalités de fréquence inférieure à 10. Les blocs numériques et catégoriels sont pondérés par l’inverse de la racine du nombre de colonnes d’origine de chaque bloc pour équilibrer leurs distances. Le noyau RBF utilise `gamma = 1 / médiane des distances euclidiennes au carré` sur un échantillon déterministe de 512 lignes d’apprentissage. Nyström utilise 128 composantes et une graine fixe. La régression quantile de scikit-learn utilise `quantile=0.5`, le solveur HiGHS et une pénalité L1 sur les coefficients des fonctions Nyström. Le choix de L1 fournit une régularisation directe et un problème linéaire exact pour la perte quantile dans cet espace de faible rang.

## Validation et grille

- Cinq plis externes de graine 170319. Réutiliser uniquement les prédictions P12 alignées de P20-A. Les trois autres configurations sont calculées dans chaque pli.
- Trois plis internes de graine `320319 + pli externe` pour choisir `alpha` parmi 0,0001 et 0,001. Le premier permet davantage de coefficients, le second teste une régularisation plus forte. Choisir la plus petite MAE moyenne interne, préférer 0,001 en cas d’égalité.
- Dans chaque sous-pli, reconstruire les variables auxiliaires S5 à partir du seul apprentissage interne. Les transformations, la largeur du noyau, les points Nyström et la régression sont ajustés sur l’apprentissage correspondant. La cible de validation est masquée. Pour la sélection, seuls les négociables nécessitent un modèle. Les prix fermes donnent zéro.
- Réajuster le noyau choisi sur l’apprentissage externe complet. S5 sans correction conserve ses paramètres historiques. La graine des estimateurs est fixe pour chaque pli. Aucun poids de mélange n’est réglé sur les validations.

## Critères et coût

Rapporter MAE globale, par pli et segment, paramètres sélectionnés, corrélation des résidus et écarts de prédictions. Les deux comparaisons principales, noyau et mélange contre P12, utilisent 5 000 tirages appariés de vendeurs avec correction simultanée max-|t|. Un candidat est retenu si le gain contre P12 atteint 0,03, si au moins quatre plis sur cinq sont favorables et si la borne basse simultanée est positive. Les segments sont descriptifs.

Le plan comprend 15 préparations internes, 5 préparations externes, 30 régressions quantiles internes, 5 réajustements et 5 HGB S5 sans correcteur. La durée est estimée entre 4 et 15 minutes selon HiGHS et les auxiliaires. Le plafond est 20 minutes. Sauvegarder par pli et signaler toute validation incomplète. Les données externes, modèles préentraînés et partitions réservées 8173/9029 restent exclus. Aucune soumission ni opération Git.
