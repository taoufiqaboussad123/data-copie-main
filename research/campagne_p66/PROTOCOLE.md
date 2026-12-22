# P66 — Exceptions aux prix fermes

## Diagnostic préenregistré

Population `price_firm=1`. Comparer `discount>0` à `discount=0`, décrire
les distributions et les groupes vendeur, année ≤2011, km absent, ville,
prix relatif et interactions vendeur–année–km, vendeur–prix et km–prix.
Le prix relatif est le log du prix normalisé moins la médiane du train du pli
pour marque–modèle–année (au moins 10), sinon marque–modèle, sinon marque,
sinon ensemble. Trois classes sont définies par ±log(1,2). Le prix de
validation n’entre pas dans la référence. Plis historiques 220319, S11 P45.

Comparer les pertes absolues S11, zéro et la branche P22 partagée sur les
prix fermes. Vérifier que S11 = 0,25 × P22 partagé sur ce segment. Rapporter
les différences par pli et un bootstrap apparié par vendeur (5 000 tirages).
La règle zéro constitue un témoin descriptif, aucun ajustement.

## Décision conditionnelle

Une phase 2 est justifiée si zéro dépasse S11 d’au moins 0,01 point de MAE
sur les prix fermes avec ≥4/5 plis favorables, ou si un groupe prédéfini
d’au moins 40 annonces dépasse 50 % de remises positives avec ce taux dans
au moins 3 plis. Ces seuils sont des filtres exploratoires, sans preuve de
prédictibilité. Tenir compte du fait que P2 testait déjà un modèle spécifique
de probabilité positive et de quantile conditionnel. La nouvelle comparaison
ne doit pas répéter exactement P2, et doit exploiter le signal relatif et
géographique diagnostiqué. Sans ce filtre, arrêter sans entraînement.

Si le filtre passe, tester une seule variante spécialisée, avec régression
logistique régularisée et Ridge sur log-remises positives, et distribution
empirique des résidus positifs obtenus en trois sous-plis. Prétraitement et
référence de prix reconstruits dans chaque sous-pli. Pour P(Y>0)=p, prédire
0 si p≤0,5, sinon le quantile positif de niveau 1−0,5/p. Garder S11 à
l’identique sur les prix négociables. Aucune sélection de paramètres externe.
Budget total 15 minutes. Aucun envoi, Git, donnée externe ou pli réservé.
