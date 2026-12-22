# P107 — Protocole pilote avant lecture des scores

Les plis vendeur figés 1 et 3 de P106 sont utilisés. Comparaison stricte sur leurs 2205 lignes et avec `P106_grouped_oof.csv`. P104 n'a pas de predictions obtenues sur cette partition : aucun gain contre P104 ne sera déduit d'une MAE groupée.

Configurations limitées :

1. Runner fourni, CatBoost quantile 0.5 : 1200 arbres, depth 6, .045, L2 8, graine 107, features économiques et comparables du train, catégories natives. Contrôle reproductible même si CatBoost MAE a déjà perdu dans P32/P38; nouvelle comparaison sur partition vendeur fixe, pas de sweep historique.
2. Hurdle CatBoost sur la même matrice : 2 classifieurs Logloss indépendants pour Y<=0, Y<=.3 (600 itérations, depth 5, .045, L2 8) puis MultiQuantile sur les seules cibles >.3 (600 itérations, depth 5, mêmes régularisations; grille P106 .025/.075/.15/.25/.35/.5/.65/.8/.9). Projeter les probabilités cumulées par max, trier les quantiles et conserver les atomes. Convertir sur la grille P106. Un seul choix, sans ajustement externe. Cette variante apporte une tête commune multiquantile native plutôt que retrainer un ensemble HGB déjà exploré.
3. Pool CDF 50/50 de CatBoost hurdle et `pool_control` P106; pool des probabilités cumulées puis médiane, jamais une moyenne des médianes présentée comme une CDF. Les CDF P106 proviennent exactement de ces mêmes plis vendeur et n'ont pas appris sur leur validation; les archives float32 sont vérifiées par correspondance des médianes (tolérance 1e-4). Comparaison avec HGB hurdle et censuré P106.

Critère d'extension : gain pondéré >=.03 MAE contre le pool P106 sur les deux plis et gains positifs sur chacun, pour au moins une variante. Si oui compléter les cinq plis pour les variantes prometteuses (la recette hurdle produit conjointement son pool). En cas de gain complet >=.03, au moins 3/5 plis favorables et IC bootstrap vendeur cohérent, tester le modèle autonome correspondant sur les deux seeds historiques P104. Si seul le pool passe, la composante P106 groupée n'est pas une CDF historique sur P104; ne pas l'assimiler à P104. Toute comparaison historique nécessite une extrapolation explicite du candidat autonome et pas de méta-apprentissage sur OOF aplaties. Aucun réglage au leaderboard. Tous les candidats restent exploratoires, aucune partition de confirmation indépendante.

TabPFN non autorisé en l'état de la documentation locale (HANDOVER) et absent de l'environnement CatBoost. Pas de poids téléchargés.
