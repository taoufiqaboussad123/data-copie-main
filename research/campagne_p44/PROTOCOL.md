# P44 · Confirmation géographique

Deux validations croisées à cinq plis, graines 8173 et 9029. Sur chaque pli, reconstruire S9 sur les seules lignes d’apprentissage. S9 vaut 75 % S8 et 25 % P22 partagé. Utiliser les recettes historiques et leur calendrier de graines internes. Les trois branches S8 conservent leurs poids 50/25/25.

Pour chaque annonce négociable, retenir les annonces négociables du train de la même ville, d’un autre vendeur, à distance euclidienne strictement inférieure à 0,02° en latitude et longitude. Calculer M sur toutes les négociables de la ville du train, m sur les voisins et n leur nombre. Appliquer `clip(S9 + 0.5*n/(n+5)*(m-M), 0, 100)`. Sans voisin et pour les prix fermes, garder S9. Les réponses de validation servent uniquement au calcul des métriques après prédiction.

Paramètres de P43 figés. Mesurer la MAE et les gains par pli, ville et type de vendeur pour chaque graine. Rapporter les deux résultats séparément, car les mêmes annonces sont réutilisées. La confirmation exige un gain global positif aux deux graines, avec au moins quatre plis favorables pour chacune. Consommation limitée à la moitié des processeurs logiques accessibles au processus par affinité Windows. Données officielles uniquement. Aucun envoi ni opération Git.
