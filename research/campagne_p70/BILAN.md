# P70 — Copule des rangs de prix et de remise

## Conclusion

Le pilote corrigé est défavorable à S11. Il n’a pas été étendu aux quatre
autres plis. La copule améliore le témoin probabiliste direct de 0,0677 point,
mais perd 0,4434 point face à S11 sur ce pli. Ce constat ne permet pas de
rejeter toute copule ni de conclure sur cinq plis.

## Protocole et provenance

Pli 1 de la graine 220319, 1 000 annonces, dont 753 négociables et
247 à prix ferme. Seul le train officiel est utilisé. Les prédictions S11
archivées servent de témoin, sans réentraînement. Les autres plis et les
partitions de confirmation ne sont pas évalués.

Sur les négociables, F décrit le log-prix par une loi de Student à 5 degrés
de liberté, avec position additive et dispersion variable. G décrit les
classes de remise par un modèle ordinal pénalisé, avec masses exactes en
0 et 0,3. Le prix est représenté à la prédiction par un intervalle de
500 MAD. Les trois sous-plis internes produisent les intervalles de rang
hors pli pour apprendre la dépendance. Les transformations et marges
finales sont ajustées sur le seul apprentissage externe. Les seuils et
pénalités sont fixés dans le protocole. Les prix fermes reçoivent zéro dans
les trois modèles expérimentaux, ce qui limite leur capacité à traiter les
exceptions positives.

Le premier pilote utilisait une copule commune. Après contrôle de la
formulation de P68, le second utilise deux copules, selon la disponibilité
du kilométrage, rétrécies vers une copule commune. La correction est
documentée dans AMENDEMENT.md. Les deux exécutions sont conservées.

## Résultats du pilote corrigé

| Modèle | MAE | Gain sur S11 |
|---|---:|---:|
| S11 | 3,20976 | — |
| B0, marges indépendantes | 3,91570 | −0,70594 |
| B1, contrôle avec écart de prix, sans copule | 3,72090 | −0,51114 |
| B2, copules par disponibilité du km | 3,65320 | −0,44344 |

Le premier pilote à copule commune obtenait 3,64350. Cette différence
descriptive n’a servi à régler aucun paramètre. Le pilote corrigé échoue au
critère de gain fixé contre S11. Il prend environ 5,3 secondes, le premier
3,5 secondes. La projection de 29,4 secondes pour cinq plis n’a pas été
exécutée. L’arrêt est motivé par la performance, pas par le budget.

| Segment | Effectif | S11 | B1 | B2 |
|---|---:|---:|---:|---:|
| Négociables | 753 | 3,49597 | 4,15830 | 4,06839 |
| Prix fermes | 247 | 2,33722 | 2,38745 | 2,38745 |
| Anciens (année ≤ 2011) | 404 | 4,43847 | 5,19802 | 5,17376 |
| Km absent | 163 | 6,05796 | 6,60736 | 6,59018 |
| Particuliers | 599 | 3,53564 | 4,09900 | 4,02705 |
| Anciens négociables sans km | 96 | 7,02434 | 7,61667 | 7,67083 |

## Calibration et contrôles

Sur les 753 négociables, le PIT du prix a une moyenne de 0,498 et une
distance de Kolmogorov à l’uniforme de 0,030. Cela ne garantit pas la
calibration conditionnelle. Pour B2, le score de Brier du zéro est 0,124 et
celui de 0,3 est 0,109. Parmi les 53 probabilités de zéro entre 0,4 et 0,6,
la moyenne prédite est 0,494 et la fréquence observée 0,377. Sans km, la
probabilité moyenne de zéro est 0,077 contre 0,199 observé sur 136 annonces.
Les scores et les détails par rang de prix sont dans run2/.

Les probabilités sont non négatives, les sommes des lignes et colonnes
respectent 1/4 à la précision numérique, et la CDF est monotone aux seuils.
L’erreur maximale de normalisation est 1,1 × 10⁻¹⁶. Le contrôle des
inégalités de médiane réussit. Avec des masses ponctuelles, la couverture
stricte et inclusive de B2 est respectivement 0,436 et 0,526, encadrant 0,5.
Les solveurs ont signalé leur convergence, avec arrêt sur la variation
relative de l’objectif possible. La norme du gradient de prix atteint 1,028
dans un sous-pli, donc la précision d’optimalité reste une limite.

Le bootstrap descriptif par blocs géographiques de 0,05° donne pour le gain
B2 contre S11 un intervalle à 95 % de [−0,574 ; −0,304]. Les tailles
0,02° et 0,1° sont également défavorables. Ces intervalles conditionnels à
un seul pli ne sont pas une confirmation indépendante ni une correction
pour toutes les comparaisons. Les résultats par ville et en retirant chaque
ville sont dans analysis.json.

## Interprétation

La dépendance estimée améliore ici le modèle probabiliste moins complet.
Elle ne compense pas la perte face à S11. Le manque de calibration dans
certains sous-groupes, la représentation additive et le traitement fixe des
prix fermes peuvent contribuer à cet écart. Le pilote ne permet pas
d’attribuer l’écart à une cause unique. Avec des marges discrètes, la copule
n’est pas identifiable de manière unique entre les coupures.

S11 reste la référence. Aucun autre entraînement, aucune soumission Kaggle
et aucune opération Git n’ont été réalisés pour cette clôture.

## Fichiers

- PROTOCOLE.md et AMENDEMENT.md décrivent les décisions.
- models.py, run.py, run_v2.py, analyse.py, analyse_v2.py et diagnostics.py
  contiennent les calculs reproductibles.
- run1/ et run2/ contiennent prédictions, paramètres, contrôles et analyses.
