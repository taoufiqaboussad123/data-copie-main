# P20-C · régression quantile à noyau

## Décision

Conserver P12 avec son correcteur résiduel. Le noyau Nyström obtient **3,49269** de MAE contre **3,19155** pour P12. Le mélange 50/50 atteint **3,27746**. Les deux candidats perdent sur les cinq plis et ne passent pas les critères préenregistrés.

## Résultats hors pli

| Modèle | MAE | Gain vs P12 | IC 95 % simultané du gain | Plis favorables |
|---|---:|---:|---|---:|
| S5 sans correction | 3,23903 | −0,04748 | descriptif | — |
| Noyau quantile | 3,49269 | −0,30114 | [−0,35807 ; −0,24421] | 0/5 |
| P12 | 3,19155 | — | — | — |
| P12 et noyau, 50/50 | 3,27746 | −0,08591 | [−0,11528 ; −0,05654] | 0/5 |

Le noyau perd aussi **0,25366** point face à S5 sans correction. La comparaison à S5 isole mieux le changement de famille de modèle. Les IC contre P12 utilisent 5 000 tirages appariés de vendeurs entiers avec correction max-|t| des deux comparaisons principales.

| Pli | S5 sans correction | Noyau | P12 | Mélange |
|---:|---:|---:|---:|---:|
| 1 | 3,16775 | 3,42608 | 3,11026 | 3,18563 |
| 2 | 3,14011 | 3,40222 | 3,10581 | 3,18472 |
| 3 | 3,37971 | 3,69949 | 3,34008 | 3,47463 |
| 4 | 3,16500 | 3,34519 | 3,15484 | 3,18925 |
| 5 | 3,34256 | 3,59048 | 3,24676 | 3,35306 |

## Complémentarité

La corrélation des résidus signés du noyau et de P12 vaut **0,92377**, celle des pertes absolues **0,90352**. Les résidus ont des signes opposés sur 10,78 % des lignes. L’écart absolu moyen des prédictions vaut 1,39444 point. Cette différence de comportement ne suffit pas à rendre le mélange utile, qui dégrade la MAE sur chaque pli.

## Segments

| Segment | n | Gain noyau vs P12 | Gain mélange vs P12 |
|---|---:|---:|---:|
| Négociables | 3 794 | −0,39686 | −0,11321 |
| Négociables professionnels | 1 435 | −0,44805 | −0,16939 |
| Négociables particuliers | 2 359 | −0,36572 | −0,07904 |
| Kilométrage absent | 816 | −0,38327 | −0,14018 |
| Anciens négociables sans km | 492 | −0,57057 | −0,21520 |
| Prix ferme | 1 206 | 0 | 0 |

Les segments sont descriptifs et se recoupent. Les pertes se concentrent sur les annonces négociables.

## Méthode et limites

Le rang était fixé à 128. La pénalité L1 de la régression médiane HiGHS a été choisie sur trois plis internes à chaque apprentissage externe parmi 0,0001 et 0,001. La valeur 0,0001 a été choisie cinq fois. Les largeurs RBF ont été calculées sur chaque apprentissage, avec `gamma` externe entre 0,29562 et 0,30283. Les auxiliaires S5 ont été reconstruits dans chaque sous-pli et les transformations ajustées sur les seuls négociables d’apprentissage. Le mélange était fixé à 50/50 avant calcul.

Le calcul a pris **172,7 s**. Cette expérience évalue un noyau, un rang et une grille limités. Elle ne démontre pas que toute méthode à noyau échouerait. Le rang et les paramètres ne sont pas sélectionnés à partir des plis externes. Les intervalles conditionnent sur les prédictions OOF et les plis de développement ont déjà servi en recherche. Aucune partition réservée, donnée externe ou modèle préentraîné n’a été utilisé.

[Protocole](PROTOCOLE_P20_C.md) · [Analyse](p20c_analysis.json) · [Paramètres et durées](p20c_run.json) · [Segments](p20c_segments.csv) · [Prédictions](p20c_oof.npz)

Pour reproduire dans une copie de travail avec les archives P20-A, exécuter `python -B -m research.campagne_p20.run_p20c`, puis `python -B -m research.campagne_p20.analyze_p20c`.
