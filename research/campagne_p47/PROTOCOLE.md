# P47 · Voisinage géographique et économique

Utiliser les cinq plis 220319 et les prédictions S9 OOF archivées. Reconstituer S11 avec la règle P45 figée. Les graines de confirmation restent exclues de la sélection.

Pour chaque requête négociable, chercher au plus 20 voisins à moins de 0,04° dans la même ville, chez un vendeur différent, dans le train du pli. Conserver les poids uniformes de S11 comme témoin. La moyenne de ville M utilise toutes les négociables du train de cette ville. Appliquer `clip(S9 + 0,5 × n/(n+5) × (m − M), 0, 100)` où m est la moyenne pondérée des remises voisines. Les prix fermes et les lignes sans voisin gardent S9.

Trois variantes fixes changent uniquement les poids de la moyenne m.

1. Prix et âge. Poids `exp(−|log(Pi/Pj)|/log(1,5) − |année_i−année_j|/5)` après normalisation des unités de prix.
2. Prix, âge et véhicule. Multiplier les poids précédents par 2 pour la même marque et par 4 pour le même couple marque–modèle.
3. Vendeur et kilométrage. Partir des poids uniformes et multiplier par 2 pour le même type de vendeur et par 2 pour le même statut de kilométrage manquant.

Les échelles sont fixées avant calcul. Comparer à S11 et S9, par pli et par segments de vendeur et disponibilité du kilométrage. Utiliser 5 000 tirages bootstrap appariés par vendeur. Les intervalles sont exploratoires et conditionnels aux prédictions. Aucun ajustement après lecture des résultats. Les plis de développement ont déjà servi à la sélection de S11. Les résultats demandent une confirmation distincte avant toute promotion.

Limiter le CPU à la moitié des processeurs accessibles comme en P44. Budget maximal 15 minutes. Aucune soumission ou opération Git.
