# P84 — Structure monétaire des remises

## Conclusion

Les données ne montrent pas de concentration monétaire robuste au-delà de celle attendue après permutation conditionnelle. Aucun gain de MAE n’a été mesuré. S11 reste inchangé et aucune grille monétaire n’est imposée.

## Données et méthode

Les 5 000 annonces du train officiel ont été utilisées. Les 63 prix bruts inférieurs à 1 000 ont été multipliés par 1 000 selon la convention historique. La cible est exactement sur une grille de 0,1 point. On calcule D = P × Y / 100 et Pnet = P − D. Une proximité de 1 MAD est distinguée de la compatibilité avec un arrondi supposé de ±0,05 point. Cette dernière hypothèse ne prouve pas que la cible a réellement été arrondie ainsi.

On compte 1 787 remises nulles, 542 remises de 0,3 % et 2 671 remises supérieures à 0,3 %. Aucune valeur observée n’est strictement entre 0 et 0,3 %. Les deux premières classes sont entièrement déterminées par P. En particulier D = 0 est toujours un multiple, sans constituer une preuve de négociation en montant rond.

Les 999 permutations des remises positives supérieures à 0,3 % sont réalisées dans des groupes de prix comparables, de type de vendeur, de prix ferme et de pli. 2 585 observations peuvent être permutées. La largeur principale des classes de log-prix est 0,20, avec sensibilités 0,10 et 0,40. Les 16 tests principaux sont corrigés par Holm. Les plis de diagnostic sont une partition descriptive reproductible, sans utilisation des graines de confirmation.

## Résultats

Pour D, les nombres observés et les moyennes sous permutation sont les suivants.

| Multiple MAD | À ≤ 1 MAD, observé / témoin | Compatible avec l’arrondi, observé / témoin |
|---|---:|---:|
| 100 | 121 / 127,95 | 2 101 / 2 110,15 |
| 500 | 23 / 23,64 | 826 / 806,52 |
| 1 000 | 9 / 12,62 | 443 / 429,00 |
| 5 000 | 3 / 2,95 | 90 / 85,24 |

Pour Pnet, les résultats à 100 et 500 MAD sont identiques puisque les 5 000 prix normalisés sont multiples de 500. À 1 000 MAD, on observe 9 contre 12,56 pour la proximité et 442 contre 430,30 pour l’arrondi. À 5 000 MAD, on observe 2 contre 3,07 et 93 contre 90,13. Tous les p ajustés principaux valent 1. Les observations par prix, vendeur et pli figurent dans `stabilite.csv`. Leurs écarts descriptifs changent selon les groupes et ne constituent pas des confirmations indépendantes.

Le prix est multiple de 1 000 pour 2 485 annonces et de 5 000 pour 533. Ce caractère rond explique pourquoi une comparaison naïve à une distribution uniforme de montants serait trompeuse. Les permutations à prix strictement identique rendent les nombres globaux de correspondances invariants, car elles conservent les couples prix-remise à permutation près.

## Conséquence prédictive

Une grille supposée de D à 1 000 MAD ne conserve que 16,6 % des remises observées supérieures à 0,3 % avec la tolérance d’arrondi. À 5 000 MAD, elle n’en conserve que 3,4 %. La grille à 100 MAD conserve 78,7 %, presque autant que le témoin. Une contrainte dure exclurait donc beaucoup de valeurs réelles. Même une concentration significative ne garantirait pas une amélioration de la médiane conditionnelle, qui est la prédiction optimale pour la MAE.

## Nouveauté et limites

P5 avait déjà examiné des multiples monétaires avec un témoin de permutation global. P84 affine ce diagnostic par des témoins conditionnels, la précision de la cible et la distinction D/Pnet. P2 et P5 exploitaient le prix net, sans établir une règle de grille. P33 portait sur les informations techniques de version. P60 envisageait d’arrondir les prédictions à 0 et 0,3 %, sans évaluation valide faute d’artefacts imbriqués. P67 examinait les unités et les arrondis de prix. Ces travaux ne sont pas des preuves indépendantes d’une grille de négociation en MAD.

Les strates de prix sont approximatives et l’arrondi réel est inconnu. L’absence de signal détecté ne démontre pas l’absence de négociations en montants ronds. Aucun entraînement, test Kaggle, changement de S11 ou usage des partitions de confirmation n’a été réalisé.

## Archives

`PROTOCOLE.md` décrit le protocole. `diagnostic.py` reproduit le diagnostic. `results.json`, `observations.csv`, `permutations.csv` et `stabilite.csv` contiennent les résultats détaillés.
