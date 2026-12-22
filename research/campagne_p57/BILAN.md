# P57 · Prédictibilité du signe des résidus S11

## Décision

Un signal de signe est détectable avec le GBM peu profond, y compris sur les anciens négociables sans km. Il mérite une étude ultérieure après autorisation. Il ne démontre aucun gain de MAE pour une correction. S11 reste la référence à 2,90427 sur Kaggle. Aucune correction prédictive, soumission ou opération Git.

## Méthode

Le [protocole](PROTOCOLE.md) distingue les résidus négatifs, nuls et positifs, avec une tolérance de 10⁻⁶. La mesure principale est l’AUC positif contre négatif **parmi les résidus non nuls**, avec le score p(positif)/(p(positif)+p(négatif)). Elle ne mesure pas la capacité à reconnaître à l’avance les résidus nuls. Les AUC un contre tous, Brier, classes et tableaux de calibration sont aussi archivés.

Pour les plis aléatoires 220319, les résidus d’apprentissage du classifieur proviennent du quart interne P53, prédit par S11 sur les trois autres quarts du train externe. Les prédictions externes S11 viennent de P45. Pour GroupKFold vendeur, les vendeurs du pli externe sont absents du train. Une séparation interne par vendeur fournit les résidus de calibration. S11 a été reconstruit pour cette calibration et pour le pli externe. Aucun résidu OOF global n’a servi de cible interne. Les transformations sont ajustées sur la calibration interne uniquement. Les modèles utilisent les données officielles, sans `n_messages` ni identifiant comme prédicteur.

## AUC conditionnelle

| Protocole | Modèle | Toutes les annonces | Anciens négociables sans km |
|---|---|---:|---:|
| Aléatoire | Logistique | 0,5464 [0,5275 ; 0,5635] | 0,5341 [0,4853 ; 0,5845] |
| Aléatoire | GBM | 0,6324 [0,6148 ; 0,6507] | 0,5566 [0,5044 ; 0,6059] |
| Vendeur | Logistique | 0,5492 [0,5269 ; 0,5704] | 0,5404 [0,4907 ; 0,5970] |
| Vendeur | GBM | 0,6260 [0,6062 ; 0,6460] | 0,5840 [0,5283 ; 0,6372] |

Les intervalles sont des bootstrap par vendeur à 1 000 tirages, conditionnels aux prédictions. Les cinq plis sont terminés dans les deux protocoles. Le GBM dépasse 0,53 sur au moins quatre plis sur cinq, globalement et dans le segment, dans les deux protocoles. Pour le segment, ses AUC par pli sont 0,585 / 0,576 / 0,601 / 0,473 / 0,562 en aléatoire, et 0,517 / 0,537 / 0,659 / 0,578 / 0,546 par vendeur. Les effectifs réduits rendent ces valeurs variables. La logistique ne satisfait pas le critère de stabilité sur le segment.

## Classes et calibration

En aléatoire, les classes négative / nulle / positive comptent 1 835 / 1 149 / 2 016 sur 5 000. Le segment de 492 annonces donne 242 / 11 / 239. En validation vendeur, ces effectifs deviennent 1 845 / 1 135 / 2 020 et 243 / 8 / 241, car S11 est réentraîné. Sur tout le train, 35,74 % des remises valent zéro et 10,84 % valent 0,3 %. Une remise nulle peut produire un résidu négatif si S11 prédit plus de zéro.

Le Brier multiclasse du GBM vaut 0,4463 en aléatoire et 0,4458 par vendeur, contre 0,5130 et 0,5133 pour la logistique. L’erreur de calibration par classes de probabilité pour le score conditionnel du GBM vaut 0,0651 et 0,0572 globalement, 0,0927 et 0,0681 sur le segment. La calibration détaillée et les AUC un contre tous figurent dans [results.json](results.json).

## Variables et limites

La famille contenant la prédiction S11 domine l’importance par permutation du GBM, avec une baisse moyenne d’AUC de 0,138 en aléatoire et 0,122 par vendeur. Les caractéristiques d’annonce et les catégories contribuent aussi, avec des effets plus faibles. Une permutation est faite par famille et pli. Les variables sont corrélées et ces écarts ne mesurent pas un effet causal.

Une partie du signal vient de la frontière de prédiction. Parmi les négociables avec S11 strictement entre 0 et 100, l’AUC GBM descend à 0,5618 en aléatoire et 0,5569 par vendeur. Sur les anciens sans km dans cet intérieur, elle vaut 0,5490 et 0,5734. Ce contrôle descriptif a été ajouté après l’analyse principale, sans réentraînement. Voir [boundaries.json](boundaries.json).

Le signe ne renseigne pas directement sur la taille d’une erreur. Une AUC supérieure à 0,5 ne garantit pas qu’une correction améliore la médiane ou la MAE. Les données et plis ont déjà servi aux recherches précédentes. Aucun plancher théorique ni score Kaggle futur ne peut être déduit de ce diagnostic.

## Archives et reproduction

[Probabilités OOF alignées](oof_aligned.npz) · [Sorties par pli](.) · [Exécution](execution.json) · [Planification parallèle](parallel_execution.json). Le calcul principal a pris environ 895 s de temps écoulé, avec trois workers supplémentaires pour respecter le plafond de 1 200 s. Le parallélisme a été ajouté pour le coût, sans changer les modèles ni les partitions. Les graines 8173 et 9029 n’ont pas été utilisées.

Dans une copie de travail, exécuter `python -B -m research.campagne_p57.reproduce`, puis `python -B -m research.campagne_p57.analyze`, `python -B -m research.campagne_p57.boundaries` et `python -B -m research.campagne_p57.export`. Les paramètres et prédictions par pli restent archivés. S11 et les anciennes soumissions sont inchangés.
