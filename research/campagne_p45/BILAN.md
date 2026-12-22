# P45 · Variantes géographiques

Sur les cinq plis de développement 220319, le voisinage adaptatif obtient la meilleure MAE, **2,99084**. P44 obtient 3,00554 et S9 3,09992. Les graines 8173 et 9029 n’ont pas servi à sélectionner les variantes.

| Variante | MAE | Gain sur P44 | Plis favorables sur P44 |
|---|---:|---:|---:|
| Distance Haversine, 2 km | 3,00453 | 0,00102 | 2/5 |
| Pondération par proximité | 2,99912 | 0,00643 | 5/5 |
| Jusqu’à 20 voisins à moins de 0,04° | 2,99084 | 0,01470 | 5/5 |

L’intervalle bootstrap vendeur à 95 % du gain adaptatif sur P44 est [0,00461 ; 0,02537]. Celui de la pondération est [0,00326 ; 0,00964]. Celui de la distance Haversine est [−0,00358 ; 0,00555]. Le critère préenregistré de quatre plis favorables pour chaque variante n’est pas atteint pour Haversine. La combinaison reste en attente.

Le calcul a pris environ 1,8 seconde, avec une affinité CPU limitée à la moitié des processeurs accessibles. Les voisins proviennent exclusivement du train du pli, de la même ville et d’un vendeur différent. La cible de validation est masquée. Les prédictions S9 OOF archivées sont alignées sur les plis 220319 et P44 est reproduit à 0,00001 près.

Les intervalles sont exploratoires et conditionnels aux prédictions. Les plis ont déjà servi à sélectionner P44. Le résultat adaptatif mérite une confirmation indépendante après autorisation. Aucun entraînement supplémentaire, envoi Kaggle ou opération Git.

[Protocole](PROTOCOLE.md) · [Résultats et segments](results.json) · [Prédictions](oof_aligned.npz) · [Code](run.py).
