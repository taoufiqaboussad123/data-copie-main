# P25 — optimisation de S8

## Décision

Conserver S8. Le mélange prédéfini avec la capacité sélectionnée atteint 3,11627 de MAE OOF contre 3,12259 pour S8 sur les mêmes plis. Le gain de 0,00632 reste inférieur au seuil de 0,03 et son intervalle corrigé inclut zéro. Le modèle optimisé seul atteint 3,11917. Aucun candidat ne satisfait les critères. Le score Kaggle officiel reste 3,04037, obtenu par S8.

## Diagnostic et paramètres

L’inventaire complet des paramètres installés et des versions figure dans [audit.json](audit.json). Les trois branches partagent les paramètres suivants. Les poids restent 50 % pour A, 25 % pour le S5 historique et 25 % pour le S5 diversifié. A sépare les composantes A et B. Les deux autres utilisent le prix net et diffèrent par leurs partitions internes, avec un décalage de 1 000 003 dans la branche diversifiée.

| Composante | Réglage S8 | Historique et portée de P25 |
|---|---|---|
| HGB principal | Quantile 0,5, 300 itérations, 15 feuilles, minimum 25, taux 0,08, L2 3, arrêt anticipé désactivé | Ancien HGB comparé avant S8. P25 teste les feuilles et le minimum par feuille sur une sélection interne. |
| Encodage | Médiane et indicateurs numériques, catégories OneHot avec fréquence minimale 10, inconnues ignorées | Seuil fixe avant P25. Valeurs 3, 5 et 20 également explorées. |
| Ridge | Alpha 1,5, `lsqr`, tolérance 1e-6, intercept | P9 a changé la cible, P10 la factorisation. Alpha n’a pas été optimisé dans S8. Grille proposée mais différée. |
| LightGBM de prix | L1, 350 arbres, 20 feuilles, taux 0,03, minimum enfant 35, L2 5, 4 threads | Représentation de prix comparée auparavant. Paramètres conservés. |
| Correcteur HGB | Quantile 0,5, 120 itérations, 7 feuilles, minimum 45, taux 0,04, L2 8, arrêt anticipé désactivé | P20-B a étudié le retrait et les partitions du correcteur. Paramètres conservés dans P25. |

Une courbe sur le premier sous-pli interne, pour le HGB principal de la branche A et les annonces négociables, donne les MAE suivantes.

| Itérations | Entraînement | Validation interne |
|---:|---:|---:|
| 50 | 3,0149 | 4,1147 |
| 100 | 2,6273 | 4,0322 |
| 150 | 2,4320 | 4,0025 |
| 200 | 2,2920 | 3,9856 |
| 250 | 2,2098 | 3,9837 |
| 300 | 2,1391 | 3,9846 |

La validation plafonne vers 250–300 itérations alors que l’erreur d’entraînement baisse encore. Cela suggère du surapprentissage sur ce sous-pli. Une seule courbe ne permet pas de fixer un nombre optimal d’itérations pour S8.

## Protocole effectivement exécuté

Les cinq plis externes sont ceux de la graine 220319, communs à P22–P24. Les cibles externes ne sont pas utilisées pour choisir les paramètres. Une tentative interrompue a reproduit S8 au premier pli avec un écart maximal de 3,55e-15. Les OOF S8 archivées ont servi de témoins sur les cinq plis.

Les premières tentatives ont été interrompues avant un pli complet en raison d’une perte de session et du coût. [Le protocole](PROTOCOLE.md) décrit les amendements avant lecture des scores externes. Pour rester dans le budget, deux plis internes par entraînement externe ont servi à sélectionner une capacité commune à partir du HGB principal de la branche A. Les 12 configurations ont été évaluées à 100 itérations, puis les deux meilleures et le témoin à 300. Le choix minimise la MAE interne à 300 itérations. Ce choix est appliqué aux trois branches, avec auxiliaires et correcteurs reconstruits dans les plis externes. Le mélange final avec S8 a des poids fixes 50/50.

La sélection est imbriquée, mais son critère interne utilise un modèle de substitution. Il peut manquer des interactions entre branches ou avec le correcteur. Les cinq plis externes mesurent la procédure ainsi définie. Ils ne constituent pas une confirmation indépendante de décisions ultérieures.

| Pli | Feuilles / minimum / fréquence choisis | S8 | Optimisé | Mélange |
|---:|---|---:|---:|---:|
| 1 | 15 / 40 / 10 | 3,34052 | 3,33552 | 3,33407 |
| 2 | 15 / 40 / 10 | 3,09946 | 3,06396 | 3,07592 |
| 3 | 15 / 25 / 3 | 3,04517 | 3,06656 | 3,04901 |
| 4 | 15 / 40 / 10 | 2,94798 | 2,94999 | 2,94254 |
| 5 | 15 / 25 / 10 | 3,17984 | 3,17984 | 3,17984 |

Les 12 configurations et leurs scores internes sont conservés dans [run_info.json](run_info.json). La fréquence 10 et 25 observations par feuille correspondent au témoin. La phase 3 sur alpha et la phase 4 ont été différées. La porte budgétaire de Ridge a estimé environ 1 015 secondes pour une phase complète, avec seulement 254 secondes sur le dernier passage.

## Résultats et incertitude

| Modèle | MAE OOF | Gain contre S8 | Plis favorables | IC 95 % corrigé du gain |
|---|---:|---:|---:|---|
| S8 | 3,12259 | — | — | — |
| Capacité sélectionnée | 3,11917 | +0,00342 | 2/5 | [−0,01542 ; +0,02226] |
| Mélange 50/50 | 3,11627 | +0,00632 | 3/5 | [−0,00312 ; +0,01576] |

Le gain est la MAE de S8 moins celle du candidat. Le cinquième pli conserve le témoin et donne un gain nul. Le bootstrap rééchantillonne les 3 086 vendeurs par blocs, 5 000 fois, avec la graine 250320. Les intervalles utilisent l’écart-type bootstrap et une correction de Bonferroni pour les trois contrastes prévus. Ils sont conditionnels aux prédictions OOF et ne mesurent pas toute la variabilité du réentraînement.

Les résidus du modèle optimisé et de S8 ont une corrélation de 0,99556. Leur écart absolu moyen de prédiction est de 0,27868 point, avec un 90e percentile de 0,86210. Le mélange réduit cet écart de moitié. La complémentarité est donc limitée.

| Segment | Effectif | MAE S8 | Gain optimisé | Gain mélange |
|---|---:|---:|---:|---:|
| Modèle rare dans le train du pli | 917 | 3,38456 | −0,00277 | +0,00311 |
| Professionnels | 2 043 | 2,52148 | −0,00218 | +0,00177 |
| Particuliers | 2 957 | 3,53790 | +0,00729 | +0,00946 |
| Véhicules de 2011 ou avant | 1 906 | 4,45952 | +0,01652 | +0,01331 |
| Kilométrage absent | 816 | 5,71507 | +0,00926 | +0,00895 |
| Négociables anciens sans kilométrage | 492 | 6,59669 | +0,01844 | +0,01596 |

Ces segments sont descriptifs. Les gains n’ont pas fait l’objet de tests corrigés par segment. Le seuil de sélection global reste le seul critère de décision. Les détails sont dans [segments.csv](segments.csv) et [results.json](results.json).

## Coût et reproductibilité

Le passage terminé a pris 796,3 secondes, dont 169,6 / 142,9 / 216,5 / 179,0 / 88,3 secondes par pli. Les tentatives interrompues sont comptées par une borne prudente de 1 620 secondes. Le total de calcul d’entraînement est donc majoré à environ 2 416 secondes, soit 40,3 minutes. Les analyses locales supplémentaires prennent quelques secondes.

Le passage exécuté est `python -B -m research.campagne_p25.run_budget`, suivi de `python -B research/campagne_p25/analyze.py`. Le programme refuse d’écraser les résultats existants. Les prédictions alignées sont dans [oof_aligned.npz](oof_aligned.npz). [run_info.json](run_info.json) conserve les graines, choix, scores internes et empreintes.

Ne pas retenir une configuration sur la seule base des gains segmentaires. Une future recherche pourrait examiner la capacité du modèle complet avec un budget dédié, puis alpha Ridge dans une validation imbriquée. Aucun résultat de confirmation ni score Kaggle nouveau n’a été mesuré.

Seules les données officielles ont été utilisées. Les partitions 8173 et 9029, S8 et les archives antérieures ont été préservées. Aucun envoi Kaggle ni opération Git.
