# P53 · Correction spatiale des résidus de S11

## Protocole figé avant calcul

P52 n’a pas de dossier ni de processus actif identifié. Aucune expérience P52 n’est lancée ici. S11 reste la référence. Les plis externes sont ceux de 220319. Les graines 8173 et 9029 restent hors de cette étude.

S11 corrige S9 avec la moyenne des remises de voisins. P47 a modifié les poids de ces remises, P48 les zones et densités, P49 le temps. P51 a seulement décrit la corrélation résiduelle. P53 estime plutôt la médiane locale des erreurs de S11, avec des erreurs produites par des modèles qui n’ont vu aucune cible du pli externe.

Dans chaque train externe, une séparation interne déterministe KFold(4, shuffle=True, seed=530053+pli) réserve le premier quart pour construire la bibliothèque de résidus. S11 est réentraîné sur les trois autres quarts, avec les recettes historiques S8 et P22 et la correction géographique P45. Les cibles du quart interne sont utilisées après prédiction pour calculer r = Y − S11_interne. Les cibles du pli externe restent masquées. Cette bibliothèque est plus petite que le train externe et les tailles d’apprentissage diffèrent, limite acceptée pour le budget.

Pour chaque requête externe, retenir au plus 20 voisins de la bibliothèque, même ville, vendeur différent, distance en degrés strictement inférieure à 0,04. Ajouter à S11 externe 0,5 × n/(n+5) × médiane des résidus voisins, puis borner à [0,100]. Prix fermes et absence de voisins restent inchangés. Un témoin descriptif applique la médiane des résidus de la ville avec le même facteur n/(n+5). Aucun poids ni rayon n’est ajusté.

Les OOF S11 historiques sont utilisées uniquement comme prédictions externes. Leur reconstruction géographique est contrôlée à 10⁻¹⁰. Aucun résidu issu des autres plis externes n’est utilisé comme entrée. Les auxiliaires et correcteurs de chaque S11 interne sont reconstruits par les recettes historiques dans son seul train.

Mesures prévues sur les cinq plis, MAE globale, gains par pli, anciens négociables sans km (année ≤2011), couverture et bootstrap apparié par vendeur (5 000 tirages, IC 95 % exploratoire). Les plis de développement ont déjà été utilisés. Aucun choix de paramètres sur leurs résultats. Budget total maximal 900 secondes, pilote du premier pli compris. Si le budget empêche la fin, conserver les plis disponibles et signaler l’incomplétude.
