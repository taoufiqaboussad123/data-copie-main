# P20-B · variance et correction résiduelle

## Décision

Conserver P12. Sur les cinq plis 170319, retirer le correcteur augmente la MAE de **0,03744** et perd sur les cinq plis. Moyenner trois partitions internes donne **3,19277** de MAE contre **3,19155** pour P12. Le gain est négatif et incertain. Aucun candidat ne satisfait le seuil préenregistré.

## Résultats

| Configuration | MAE OOF | Gain vs P12 | IC 95 % simultané du gain | Plis favorables |
|---|---:|---:|---|---:|
| P12 | 3,19155 | — | — | — |
| Sans correcteur | 3,22899 | −0,03744 | [−0,05505 ; −0,01983] | 0/5 |
| Partition interne 1 | 3,19576 | −0,00421 | descriptif | — |
| Partition interne 2 | 3,19844 | −0,00689 | descriptif | — |
| Moyenne des trois corrections | 3,19277 | −0,00122 | [−0,00832 ; +0,00588] | 2/5 |

Le gain est la MAE de P12 moins celle du candidat. Les IC utilisent 5 000 tirages de vendeurs entiers, graine 200320, avec correction max-|t| des deux comparaisons principales. Ils sont conditionnels aux prédictions hors pli. Les deux partitions individuelles sont descriptives.

| Pli | P12 | Gain sans correcteur | Gain moyenne diversifiée |
|---:|---:|---:|---:|
| 1 | 3,11026 | −0,02349 | −0,00524 |
| 2 | 3,10581 | −0,01804 | +0,02130 |
| 3 | 3,34008 | −0,02943 | +0,00454 |
| 4 | 3,15484 | −0,03078 | −0,01281 |
| 5 | 3,24676 | −0,08545 | −0,01388 |

## Variance et segments

Sur les trois partitions internes, l’écart type moyen des prédictions individuelles est de **0,17646 point**, médiane 0,12520, 95e percentile 0,53244. La variance moyenne est de 0,07373 point². Les corrélations des prédictions vont de 0,9967 à 0,9974. L’écart type des trois MAE globales vaut 0,00347. La moyenne diversifiée change les prédictions P12 de 0,13377 point en moyenne absolue, sans gain global démontré.

| Segment | n | Gain sans correcteur | Gain diversifié |
|---|---:|---:|---:|
| Négociables | 3 794 | −0,04934 | −0,00161 |
| Négociables professionnels | 1 435 | −0,06382 | +0,00045 |
| Négociables particuliers | 2 359 | −0,04053 | −0,00286 |
| Kilométrage absent | 816 | −0,04250 | −0,00582 |
| Anciens négociables sans km | 492 | −0,08122 | −0,01461 |
| Récents négociables sans km | 142 | +0,03720 | +0,01717 |
| Prix ferme | 1 206 | 0 | 0 |

Les segments se recoupent et restent descriptifs. Les 142 annonces récentes sans km sont peu nombreuses. Aucun réglage supplémentaire n’est sélectionné sur ce groupe.

## Méthode et limites

Les deux branches de P12 restent à 50/50. Seules les partitions internes du correcteur changent. Les modèles principaux et leurs auxiliaires restent fixes pour les trois corrections. Le témoin P12 est réutilisé de P20-A. Sur le premier pli, la reproduction canonique de S5 et S6 donne un écart maximal nul pour chacune des branches. Les cibles de validation sont masquées et les auxiliaires internes sont reconstruits dans chaque sous-pli.

Le calcul a pris **663,3 s** et l’analyse 5,4 s. La dispersion mesurée porte sur trois partitions internes avec une partition externe fixée. Elle ne mesure pas la variance de toute la procédure sur de nouveaux jeux d’apprentissage. Les plis ont déjà été utilisés en recherche. Les partitions réservées 8173 et 9029 restent intactes.

[Protocole](PROTOCOLE_P20_B.md) · [Analyse](p20b_analysis.json) · [Segments](p20b_segments.csv) · [Prédictions OOF](p20b_oof.npz) · [Temps et parité](p20b_run.json)

Pour reproduire dans une copie de travail contenant les archives P20-A, exécuter `python -B -m research.campagne_p20.run_p20b`, puis `python -B -m research.campagne_p20.analyze_p20b`.
