# P21-A · complémentarité de P20-A et P20-D

## Résultat

La moyenne fixe de P20-A et P20-D obtient **3,15345** sur les cinq plis 170319, contre **3,19155** pour P12. Le gain de **0,03811** est favorable sur 5/5 plis. L’intervalle simultané à 95 % vaut **[+0,01240 ; +0,06382]**. Le mélange à trois poids égaux atteint 3,15938 et gagne 0,03217 contre P12, avec un intervalle [0,01499 ; 0,04935]. Ces résultats sont prometteurs sur le développement et demandent une confirmation indépendante.

P20-A désigne S5 avec `A` et `B` séparés. P20-D désigne le mélange des deux S5 de P20-D. Les poids étaient fixés avant cette analyse. Aucun poids n’a été recherché.

| Configuration | MAE OOF | Gain vs P12 | IC simultané 95 % du gain | Plis favorables |
|---|---:|---:|---|---:|
| P12 | 3,19155 | — | — | — |
| P20-A | 3,18135 | +0,01020 | [−0,03123 ; +0,05163] | 3/5 |
| P20-D | 3,17432 | +0,01723 | [−0,00473 ; +0,03919] | 5/5 |
| P20-A et P20-D, 50/50 | **3,15345** | **+0,03811** | **[+0,01240 ; +0,06382]** | 5/5 |
| P12, P20-A et P20-D, tiers | 3,15938 | +0,03217 | [+0,01499 ; +0,04935] | 5/5 |

| Pli | P12 | P20-A | P20-D | A/D 50/50 | Tiers | Gain A/D vs P12 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,11026 | 3,11573 | 3,09054 | 3,07138 | 3,07838 | +0,03888 |
| 2 | 3,10581 | 3,08535 | 3,07075 | 3,05522 | 3,06708 | +0,05059 |
| 3 | 3,34008 | 3,32814 | 3,33023 | 3,30529 | 3,31036 | +0,03479 |
| 4 | 3,15484 | 3,16505 | 3,14065 | 3,13133 | 3,13050 | +0,02352 |
| 5 | 3,24676 | 3,21248 | 3,23945 | 3,20401 | 3,21057 | +0,04275 |

## Complémentarité et segments

Pour P20-A et P20-D, la corrélation des résidus signés vaut 0,97420, celle des pertes absolues 0,96656. Les signes sont opposés sur 6,42 % des annonces. L’écart absolu moyen des prédictions vaut 0,74196 point. La moyenne réduit la perte de 0,02439 point face à la moyenne des pertes des deux modèles. Les erreurs restent fortement liées.

| Segment | n | Gain A/D vs P12 | Gain tiers vs P12 |
|---|---:|---:|---:|
| Négociables | 3 794 | +0,05022 | +0,04240 |
| Négociables professionnels | 1 435 | +0,03544 | +0,03058 |
| Négociables particuliers | 2 359 | +0,05921 | +0,04959 |
| Kilométrage absent | 816 | +0,06255 | +0,04558 |
| Anciens négociables sans km | 492 | +0,05415 | +0,04053 |
| Prix ferme | 1 206 | 0 | 0 |

Les segments sont descriptifs et se recoupent. Les intervalles couvrent simultanément les dix comparaisons par paires grâce à 5 000 tirages appariés de vendeurs, graine 200323. Ils conditionnent sur les prédictions déjà ajustées. La réutilisation historique des plis et la sélection de ces pistes limitent la portée du résultat.

## Alignement et coût

Les deux archives déclarent la même empreinte du train officiel. Les indices couvrent les 5 000 lignes dans le même ordre, les plis correspondent à KFold 170319, et les témoins communs sont identiques. Les archives stockent les indices de ligne; les identifiants sont retrouvés dans le train officiel grâce à cette empreinte. Les identités des mélanges et les zéros des prix fermes ont été vérifiés. L’analyse a pris environ 1 seconde de calcul, sans entraînement.

[Résultats détaillés](p21a_analysis.json) · [Segments](p21a_segments.csv) · [Prédictions](p21a_fixed_oof.npz) · [Protocole et proposition de phase 2](PROTOCOLE_P21_A.md)

## Phase 2

La complémentarité justifie d’étudier la diversification complète de P20-A. Le gain des mélanges ne prouve pas que cette nouvelle version gagnera. Le protocole proposé reprend le décalage fixe de P20-D, vérifie la parité du témoin et compare la nouvelle version et sa moyenne 50/50 sur les mêmes plis. Coût estimé de 4 à 8 minutes, plafond 20 minutes. Aucun entraînement de phase 2 n’a été lancé. Attendre l’autorisation.
