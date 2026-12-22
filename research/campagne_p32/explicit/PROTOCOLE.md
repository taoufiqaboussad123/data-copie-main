# P32 · contrôle complémentaire de valorisation explicite

Amendement après lecture des résultats externes du premier passage. Le prix net était représenté implicitement par log(P), A et B. Ajouter explicitement `log_net_estime = log(P) - A - B` et `log_marche_estime = log(1+P) - ecart_marche`. Ce sont des transformations déterministes, sans nouvelle cible.

Répéter le protocole P32 avec les deux configurations déjà fixées `(6,.05,10)` et `(4,.05,5)`, choisies uniquement par validation interne dans chaque train. Comparer HGB, CatBoost OneHot, natif et mélanges 75/25 et 50/50 à S9. Aucun correcteur. Mêmes cinq plis 220319. Le protocole et les résultats restent exploratoires après cet amendement. Ne pas sélectionner selon les résultats externes. Préserver 8173 et 9029. Budget global P32 1 500 s, marge de 45 s pour démarrages et premier essai.
