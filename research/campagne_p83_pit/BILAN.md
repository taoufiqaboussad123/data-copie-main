# P83 — PIT locaux et géographie

## Décision

Le diagnostic des trois classes de P22 révèle une association spatiale résiduelle exploratoire. Il ne démontre ni un gain de MAE après recalibration, ni une dépendance spatiale du PIT complet. Les quantiles de queue manquent pour quatre plis. S11 reste inchangé.

## Archives et faisabilité

Les cinq `fold_*.npz` de P22 contiennent `p0_shared`, `pm_shared` et la médiane `shared`, pour 5 000 lignes alignées avec P45 et le train officiel. `pm_shared` est P(Y≤0,3 | Y>0,X). Ainsi p3 = (1−p0) × pm et L = p0+p3. La classe supérieure à 0,3 a une masse 1−L. Le seul pli complet de P28 contient neuf quantiles bruts et calibrés, avec bornes de queue. Ces sorties ne constituent pas une CDF complète exacte sur la grille des valeurs possibles.

Pour une CDF discrète F, U = F(y−) + V × [F(y)−F(y−)], V uniforme indépendant. Pour les trois classes agrégées, les intervalles sont [0,p0], [p0,L], [L,1]. Le dernier intervalle perd toute information sur la position de y dans la queue. Le PIT ainsi obtenu est celui de la variable à trois classes. Sa randomisation peut rendre invisible une mauvaise forme de la queue. Pour un PIT de la cible complète, il faut une CDF monotone avec traitement explicite des sauts, de la précision au dixième et des extrémités.

## Diagnostic spatial

Le script utilise les cinq plis de développement archivés. Pour les 3 794 annonces négociables, le voisinage descriptif reprend la ville, un autre vendeur, un rayon de 0,04° et au plus vingt voisins. Les deux extrémités sont dans le même pli externe. Il reste 64 322 liens dirigés et 3 773 annonces avec voisins. Les produits de scores utilisent E[U|classe]−0,5 afin d’intégrer le bruit de randomisation. Les histogrammes PIT randomisés figurent dans `results.json`.

Le produit moyen est 0,001034 contre 0,000063 sous permutation conditionnelle. L’intervalle central des 999 permutations vaut [−0,000339 ; 0,000480], p bilatéral descriptif 0,001. Les classes sont permutées dans les strates ville, pli, type de vendeur, p0 et L discrétisés. Les cinq produits bruts sont positifs, de 0,000487 à 0,001420. Une sensibilité avec une seule annonce tirée par vendeur et des strates de risque plus fines donne 0,001714 contre 0,000317, p = 0,001, sur 27 638 liens. Le tirage est fixé par la graine 830083.

Ces tests restent approximatifs. Le risque est discrétisé, les voisins se recouvrent, les prédictions OOF ont des apprentissages dépendants et plusieurs choix historiques ont déjà été explorés. La permutation ne garantit pas l’échangeabilité conditionnelle exacte. Une dépendance des erreurs de P22 peut déjà être captée par la correction géographique de S11. S11 ne fournit aucune CDF permettant de tester directement son PIT complet.

Sur les négociables, le Brier de p0 vaut 0,11642 et celui de L vaut 0,15028. Pour L entre 0,4 et 0,6, la probabilité moyenne est 0,4920 contre 0,5097 observé (565 annonces). Les autres tranches figurent dans `results.json`.

## Nouveauté et limites

P28 calibrait les masses et quantiles sur un seul pli complet. P54 utilisait la distribution empirique des voisins et un transport de quantiles à partir d’une prédiction ponctuelle. P60 prévoyait un arrondi probabiliste sans évaluation imbriquée suffisante. P69 testait un champ spatial partagé, sans gain sur le pilote. P82 auditait les masses après mélange et géographie. Ici, la variable de calibration serait le rang PIT local de P22, appris hors pli. Ce changement de décision reste une hypothèse, avec des liens étroits aux travaux précédents.

## Protocole proposé, non exécuté

Pour chaque pli externe, reconstruire P22 et ses distributions dans des sous-plis du seul train externe. Produire des PIT internes hors pli. Sur les voisins internes de même ville et d’autres vendeurs, estimer une CDF G locale des PIT, rétrécie vers la CDF globale en cas de faible couverture. Pour une observation externe, prédire Q22(G⁻¹(0,5)); traiter les sauts et les égalités avec une convention déterministe d’inversion. Comparer P22 médian, la calibration globale, la calibration locale et S11. Préfixer le rayon, le retrait et les contrôles avant les calculs. Les prix fermes restent inchangés. Vérifier calibration, MAE appariée par vendeur et stabilité sur les cinq plis, puis confirmer sur les réserves seulement après sélection et autorisation.

Avec les seules masses, un premier test limité à trois classes est possible, mais ne remplace pas la reconstruction de la queue. Pour une décision complète, les quantiles et bornes doivent être conservés pour chaque sous-pli. Les OOF globaux ne suffisent pas à régler la calibration dans un pli externe, car certains modèles producteurs ont vu ses cibles. La reconstruction exige de nouveaux ajustements imbriqués et une vérification de provenance.

## Coût estimé

P22 historique a pris 871,5 s pour cinq plis, S8 et auxiliaires compris. P28 a pris 368,8 s pour un pli complet avec deux sous-plis internes. Ces temps ne sont pas des mesures du futur protocole. À deux ou trois sous-plis par pli, prévoir environ 30 à 90 minutes ou davantage selon la réutilisation vérifiée et la machine. Prévoir un pilote chronométré avant tout lancement complet.

Aucun entraînement, accès externe, soumission ou opération Git. Les partitions 8173 et 9029 n’ont pas été consultées.
