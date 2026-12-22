# P77 — Audit des références économiques distributionnelles

Diagnostic descriptif sans entraînement. Sources uniquement `data/train.csv`,
les OOF S11 de P45 et A/B/D de P36, sur les cinq plis 220319. Vérifier les
identifiants et plis. Les partitions de confirmation restent inutilisées.

Pour chaque négociable de validation, chercher dans le train externe des
comparables d'autres vendeurs, sans utiliser le prix de la requête pour les
sélectionner. Hiérarchie fixe avec au moins huit références, jusqu'à 40
voisins par distance technique (année, cylindrée, kilométrage). Les replis
sont explicités par le script. Les prix sont normalisés selon P1. Le prix net
reconstruit des voisins est P(1−Y/100), calculé sur le train du pli.

Décrire le rang du prix affiché, l'asymétrie des quantiles, les distances
moyennes aux prix inférieurs et supérieurs, la dispersion autour de la
requête de chaque côté, le nombre de comparables et le rang du prix affiché
dans les prix nets. Pour chaque côté, mesurer aussi l'écart quadratique
moyen en log-prix à la requête, conditionnel aux prix de ce côté. Une valeur
nulle indique un côté vide ou des prix égaux à la requête. La différence de rang net–affiché
est en partie mécanique puisque les remises sont positives.

Mesurer les associations avec le résidu signé et sa valeur absolue de S11,
dans des cellules fixes d'A, D, B, disponibilité km et support strict.
Utiliser les rangs centrés dans chaque cellule de 20 lignes au minimum.
Intervalles descriptifs par bootstrap vendeur à rangs fixés avec correction
de Bonferroni sur les seize associations rapportées. Comparer aussi les
corrélations brutes avec A et D. Les deux dispersions latérales ont été
ajoutées après le premier diagnostic des distances moyennes pour couvrir
explicitement la question des queues. Cette extension est post hoc.
Résultats exploratoires,
sans sélection de paramètres ni mesure de gain d'un nouveau modèle.

Une association résiduelle faible, instable ou redondante avec A/B/D ne
justifie pas de lancer une nouvelle campagne. Aucune prédiction modifiée.
