# P64 — Diversification de S11

P20-D a diversifié S5, pas l'ensemble S11. S8 contient déjà trois branches
S5 pondérées 50/25/25, S9 mélange 75 % S8 et 25 % P22 partagé, puis S11
applique la correction géographique déterministe de P45. P20-B ne changeait
que les plis du correcteur. P63-B est suspendue.

Pilote unique, premier pli externe KFold(5, shuffle=True, seed=220319),
identique aux archives P45. Aucun pli de confirmation. Reproduire S11 avec
décalage 0 et vérifier sa parité avec P45 avant de continuer. Trois décalages
préfixés 2000006, 3000009 et 4000012 sont ajoutés aux graines des partitions
et des estimateurs internes, y compris les auxiliaires et P22. Les décalages
historiques relatifs des branches, hyperparamètres, variables, pondérations et
règle géographique restent identiques. Seules les graines changent. Les données
du pli externe ne servent jamais à l'apprentissage. Aucun n_messages.

Comparer S11 historique, chaque variante, moyenne et médiane des trois
variantes. Mesurer MAE, gains appariés, distances de prédictions, corrélations
des résidus signés et intervalles bootstrap par vendeur (5 000 tirages, graine
640001). Intervalles descriptifs sur un seul pli, sans sélection confirmée.
Une confirmation sur cinq plis et de nouvelles graines nécessitera accord.
Budget total 900 secondes, avec arrêt avant toute nouvelle branche si épuisé.
Pas de soumission, Git, données externes ou modification des références.
