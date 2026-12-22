# P47 · Voisinage géographique et économique

**Conserver S11**, record Kaggle communiqué de 2,90427, rang 9. S9 reste archivé comme référence historique. Sur les plis de développement, aucune variante ne démontre un gain robuste sur S11.

| Variante | MAE OOF | Gain sur S11 | IC vendeur 95 % | Plis favorables |
|---|---:|---:|---|---:|
| S11 adaptatif | 2,99084 | — | — | — |
| Prix et âge | 3,06463 | −0,07378 | [−0,09872 ; −0,04917] | 0/5 |
| Prix, âge, marque et modèle | 3,07346 | −0,08262 | [−0,10872 ; −0,05766] | 0/5 |
| Type vendeur et statut km | 2,98691 | +0,00393 | [−0,00424 ; +0,01212] | 3/5 |

S9 obtient 3,09992. Le partage par type de vendeur et statut du kilométrage produit un gain faible et incertain. Les pondérations économiques réduisent le bénéfice de la moyenne locale avec les règles testées. Une autre définition de comparabilité demanderait une nouvelle hypothèse.

## Variation du signal géographique

Le gain de S11 sur S9 vaut 0,02815 chez les professionnels et 0,16499 chez les particuliers. Il vaut 0,13674 lorsque le kilométrage manque et 0,10368 lorsqu’il est renseigné. Ces groupes ont des compositions différentes. Les écarts sont descriptifs.

La variante vendeur/km gagne 0,00475 chez les professionnels, 0,00336 chez les particuliers, 0,00124 sans kilométrage et 0,00445 avec kilométrage. Chez les particuliers sans kilométrage, le gain vaut −0,00014. Les intervalles par segment n’ont pas été estimés.

## Méthode et limites

Les règles ont été fixées avant le calcul sur 220319. La reconstruction de S11 concorde à 10⁻¹² près avec les archives. Les voisins et la moyenne de ville proviennent exclusivement du train de chaque pli, avec exclusion du vendeur pour les voisins. Les cibles de validation sont masquées lors du calcul des variantes. Les prédictions S9 sont les OOF archivées des mêmes plis.

Les 5 000 tirages bootstrap par vendeur donnent des intervalles exploratoires conditionnels aux prédictions. Les plis ont déjà servi aux campagnes précédentes. Les graines de confirmation sont restées hors de cette étude. Aucun entraînement supplémentaire, aucune soumission et aucune opération Git.

[Protocole](PROTOCOLE.md) · [Résultats et segments](results.json) · [Prédictions OOF](oof_aligned.npz) · [Code](run.py).
