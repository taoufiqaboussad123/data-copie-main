# P20-D · diversification complète de S5

## Décision

Conserver P12. Le mélange des deux S5 obtient **3,17432**, contre **3,19155** pour P12 sur les mêmes plis. Il gagne sur les cinq plis, mais le gain moyen de **0,01723** reste sous 0,03 et son intervalle simultané inclut zéro.

## Résultats hors pli

| Configuration | MAE | Gain vs P12 |
|---|---:|---:|
| S5 historique | 3,20325 | −0,01170 |
| S5 diversifié | 3,19244 | −0,00089 |
| Mélange 50/50 des S5 | **3,17432** | +0,01723 |
| P12 | 3,19155 | — |

Le nouveau S5 gagne 0,01081 contre S5 historique, avec 3 plis favorables sur 5. Son IC simultané contre S5 vaut [−0,02224 ; +0,04387]. Le mélange gagne 0,02893 contre S5, avec 4 plis favorables et un IC simultané [0,01215 ; 0,04570]. Contre P12, le nouveau S5 a un IC [−0,03351 ; +0,03174] et gagne 2 plis. Le mélange a un IC [−0,00323 ; +0,03768].

| Pli | S5 | S5 diversifié | Mélange | P12 | Gain mélange vs P12 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,14655 | 3,07939 | 3,09054 | 3,11026 | +0,01972 |
| 2 | 3,11502 | 3,05989 | 3,07075 | 3,10581 | +0,03506 |
| 3 | 3,35764 | 3,35094 | 3,33023 | 3,34008 | +0,00986 |
| 4 | 3,13722 | 3,19199 | 3,14065 | 3,15484 | +0,01419 |
| 5 | 3,25983 | 3,27998 | 3,23945 | 3,24676 | +0,00731 |

## Complémentarité

La corrélation des prédictions des deux S5 est de 0,97278, celle des résidus signés de 0,97645 et celle des pertes de 0,96956. Les résidus ont des signes opposés sur 6,44 % des annonces. L’écart absolu moyen des prédictions vaut 0,71874 point, avec une médiane de 0,35692 et un 95e percentile de 2,60582. La moyenne réduit la perte de 0,02352 point par rapport à la moyenne des pertes des deux S5. Cette complémentarité est mesurable sur ces plis.

## Segments

| Segment | n | Gain mélange vs P12 |
|---|---:|---:|
| Négociables | 3 794 | +0,02271 |
| Négociables professionnels | 1 435 | +0,03844 |
| Négociables particuliers | 2 359 | +0,01313 |
| Kilométrage absent | 816 | +0,02784 |
| Anciens négociables sans km | 492 | +0,03620 |
| Prix ferme | 1 206 | 0 |

Les segments sont descriptifs et se recoupent. Les intervalles simultanés proviennent de 5 000 tirages de vendeurs entiers, graine 200322. Ils couvrent les quatre contrastes contre S5 et P12. Ils restent conditionnels aux prédictions déjà ajustées.

## Méthode et limites

Le décalage de 1 000 003 a été appliqué aux graines de partition du prix de marché, du Ridge et du correcteur, y compris dans ses sous-plis. Les graines des estimateurs et les hyperparamètres restent fixes. La version sans décalage reproduit exactement S5 sur le premier pli. Les témoins P20-A ont été réutilisés. Aucune combinaison avec P20-A n’a été calculée.

Le calcul a pris **204,8 s**. Cette expérience teste un seul décalage de graines sur une seule partition externe déjà utilisée en recherche. Les partitions 8173 et 9029 restent réservées. Aucun score Kaggle supplémentaire n’a été mesuré.

[Protocole](PROTOCOLE_P20_D.md) · [Analyse](p20d_analysis.json) · [Segments](p20d_segments.csv) · [Prédictions](p20d_oof.npz) · [Parité et durées](p20d_run.json)
