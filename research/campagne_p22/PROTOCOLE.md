# P22 · modèle séquentiel de négociation

## Préenregistrement

Le protocole est fixé avant inspection des résultats P22. Seuls les CSV officiels sont autorisés. Aucun modèle préentraîné, aucune donnée externe, aucune soumission, aucune opération Git. S8 reste figé. Les graines 8173 et 9029 restent réservées.

## Hypothèses et recette

1. Décrire exactement les valeurs de `discount`, notamment les valeurs strictement entre 0 et 0,3. Le seuil de concession minimale est `0 < Y <= 0,3`. Si cette classe contient plusieurs valeurs, sa distribution discrète interne est estimée sur le seul apprentissage avec leurs fréquences empiriques. Les classes vides ont une masse nulle.
2. Estimer `p0=P(Y=0|X)` puis `pm=P(Y<=0,3|Y>0,X)` par classification binaire. Pour `Y>0,3`, apprendre les quantiles conditionnels 0,05, 0,10, 0,20, 0,35, 0,50, 0,65, 0,80, 0,90, 0,95 par LightGBM quantile. Les quantiles sont triés par ligne pour garantir leur monotonie. Interpolation linéaire en niveau de quantile, entre 0,3 et le maximum du train pour les extrémités. Les valeurs minimales sont remplacées par leur support empirique dans `(0,0,3]`. Si une classe manque, utiliser sa fréquence constante et le repli de support documenté dans le code.
3. Médiane de la distribution complète par inversion. Si `p0>=0,5`, prédire zéro. Sinon si `p0+(1-p0)pm>=0,5`, inverser la distribution discrète minimale au niveau `(0,5-p0)/((1-p0)pm)`. Sinon inverser la distribution de queue au niveau `(0,5-p0-(1-p0)pm)/((1-p0)(1-pm))`.
4. Représentations économiques S8, avec A/B et écart au prix de marché, calculées exclusivement dans chaque apprentissage externe. Les valeurs auxiliaires des lignes d’apprentissage sont hors pli, avec les cinq sous-plis S8. Ajouter les interactions explicites `dealer`/`private` × photos × `price_firm`. Documenter l’ancienne comparaison erronée à `professional`, sans changer les références historiques.

## Comparaisons et validation

KFold externe mélangé, cinq plis, graine nouvelle 220319. Les quatre configurations utilisent les mêmes indices. S8 conserve sa recette figée de `research/submission8/prepare.py`, ses graines internes historiques et ses poids 50/25/25. P22 fixe entraîne les trois étapes sur les négociables et impose zéro aux prix fermes. P22 partagé entraîne les trois étapes sur toutes les annonces, avec `price_firm` en entrée, et prédit tous les prix. Le mélange fixe vaut `(S8+P22 partagé)/2`.

LightGBM, 150 arbres, 15 feuilles, taux 0,04, minimum 40 observations par feuille, L2=5, quatre threads. Graines déterministes par pli et par tâche, sans recherche d’hyperparamètres. Une tête binaire à classe unique renvoie sa fréquence empirique. Pas de calibration apprise ni de sélection sur le pli externe. Les probabilités sont évaluées sur les prédictions externes par tranches fixées. Les labels externes sont masqués avant chaque apprentissage. Aucune réutilisation d’OOF globales dans l’apprentissage.

Rapporter MAE globale/par pli, groupes vendeur, prix ferme, photos 0–2/3–5/6–10, ancien ≤2011, km absent, corrélations des résidus et calibration autour de 0,5. Bootstrap apparié par vendeur, 5 000 tirages, graine 220320, intervalles simultanés max-|t| des trois gains face à S8. Sélectionner seulement si gain ≥0,03, au moins quatre plis favorables et borne basse simultanée positive. Aucun réglage à partir des scores externes. Budget total de calcul 40 minutes, points de contrôle par pli, interruption si limite atteinte. Les résultats incomplets ne seront pas présentés comme validation complète.
