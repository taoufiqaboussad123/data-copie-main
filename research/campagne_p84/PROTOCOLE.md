# P84 — Grille monétaire des remises

Train officiel uniquement, sans entraînement. Normaliser le prix selon P1
(prix brut < 1 000 multiplié par 1 000). Calculer D=P Y/100 et Pnet=P−D.
Ces montants sont reconstruits depuis la cible publiée. Vérifier la grille
de 0,1 point de pourcentage de Y.

Pour les multiples de 100, 500, 1 000 et 5 000 MAD, compter les distances
≤1 MAD et la compatibilité avec un arrondi supposé de Y au dixième
([Y−0,05 ; Y+0,05], borné à [0,100]). L'arrondi réel n'est pas connu.
Séparer Y=0, Y=0,3 et Y>0,3. Les deux premières classes sont déterministes
conditionnellement au prix.

Pour Y>0,3, comparer aux permutations de Y à l'intérieur de strates de
log-prix, type de vendeur, prix ferme et pli de développement 220319.
Largeur principale 0,20 en log-prix, sensibilités 0,10 et 0,40.
La permutation conserve la distribution des Y quantifiés dans chaque strate.
Utiliser 999 tirages, graine 840084. Corriger par Holm les 16 contrastes
principaux (deux montants, quatre multiples, deux critères). Les analyses
par prix, vendeur et pli sont descriptives. Les strates de prix exacts
sont un contrôle de dégénérescence, sans test d'association utile.

Enfin, compter les dixièmes de remise compatibles avec une grille monétaire
supposée et la couverture des valeurs observées. Une contrainte ne vaut
pas preuve de gain MAE. Aucun candidat n'est entraîné ou sélectionné.
