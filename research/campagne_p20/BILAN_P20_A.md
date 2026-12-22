# P20-A · décomposition de la valeur nette

## Décision

**Conserver P12 comme référence.** Sur les cinq plis de développement 170319, séparer `A` et `B` donne la meilleure MAE parmi les variantes S5 (3,18135), mais le gain contre S5 est de 0,02190, inférieur au seuil fixé de 0,03. Quatre plis sur cinq sont favorables, et l’intervalle simultané inclut zéro. Aucune variante ne satisfait les critères de poursuite. Aucun score Kaggle nouveau n’a été mesuré.

## Résultats hors pli

Gain positif = MAE du témoin moins MAE du candidat. Les cinq plis contiennent chacun 1 000 annonces. P12 est recalculé à 50/50 sur ces mêmes plis, avec S5 et S6 rang 2. Les scores ne sont pas comparés directement à l’ancien 3,15903 obtenu sur une autre graine.

| Modèle | MAE | Gain vs S5 | IC 95 % simultané vs S5 | Plis favorables vs S5 |
|---|---:|---:|---|---:|
| S5, `G_net` | 3,20325 | — | — | — |
| S5, `G_net` + `B` | 3,18882 | +0,01443 | [−0,02188 ; +0,05074] | 4/5 |
| S5, `A` et `B` séparés | 3,18135 | +0,02190 | [−0,02056 ; +0,06436] | 4/5 |
| S6 rang 2 | 3,22160 | — | — | — |
| P12, mélange 50/50 | 3,19155 | — | — | — |

Les IC sont issus de 5 000 tirages appariés de vendeurs entiers, graine 200319. La correction max-|t| couvre simultanément les quatre contrastes des deux candidats contre S5 et P12. Les IC simples sont aussi disponibles dans [l’analyse](p20a_analysis.json). Ils sont conditionnels aux prédictions hors pli, sans réentraînement à chaque tirage.

| Pli | S5 | `G_net` + `B` | Gain vs S5 | `A`,`B` | Gain vs S5 | P12 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,14655 | 3,14628 | +0,00027 | 3,11573 | +0,03082 | 3,11026 |
| 2 | 3,11502 | 3,09178 | +0,02324 | 3,08535 | +0,02967 | 3,10581 |
| 3 | 3,35764 | 3,28902 | +0,06863 | 3,32814 | +0,02950 | 3,34008 |
| 4 | 3,13722 | 3,17694 | −0,03972 | 3,16505 | −0,02784 | 3,15484 |
| 5 | 3,25983 | 3,24009 | +0,01974 | 3,21248 | +0,04734 | 3,24676 |

En comparaison descriptive avec P12, `G_net+B` gagne 0,00273 (3/5 plis; IC simultané [−0,03364 ; +0,03910]) et `A,B` gagne 0,01020 (3/5; [−0,03022 ; +0,05062]). Les variantes sont des S5 seuls, tandis que P12 est un mélange : la comparaison principale pour isoler l’effet de la représentation est donc celle à S5.

## Segments et stabilité

| Segment | n | S5 | Gain `G_net+B` | Gain `A,B` | P12 |
|---|---:|---:|---:|---:|---:|
| Négociables | 3 794 | 3,58249 | +0,01902 | +0,02886 | 3,56707 |
| Négociables professionnels | 1 435 | 3,36325 | +0,02091 | −0,00298 | 3,36477 |
| Négociables particuliers | 2 359 | 3,71585 | +0,01787 | +0,04823 | 3,69013 |
| Sans kilométrage | 816 | 5,85849 | +0,03015 | +0,04348 | 5,86072 |
| Négociables anciens sans km | 492 | 6,75292 | +0,01006 | −0,00062 | 6,75798 |
| Négociables récents sans km | 142 | 4,82810 | +0,13843 | +0,25199 | 4,82341 |
| Km renseigné | 4 184 | 2,68541 | +0,01136 | +0,01769 | 2,67099 |
| Prix ferme | 1 206 | 2,01020 | 0 | 0 | 2,01020 |

Les segments sont descriptifs et se recoupent. Le signal sur les récents sans km est intéressant mais ne porte que sur 142 lignes, et les anciens sans km ne progressent presque pas avec `A,B`. Ne pas sélectionner sur ce sous-groupe après coup. [Tous les segments](p20a_segment_gains.csv).

Les prédictions de `G_net+B` changent en moyenne de 0,670 point par rapport à S5 (médiane 0,314; 95e percentile 2,434; maximum 6,296). Pour `A,B`, ces valeurs sont 0,783, 0,364, 2,846 et 8,439. Les corrélations de prédictions avec S5 sont respectivement 0,976 et 0,967. Les pertes restent fortement corrélées (0,973 et 0,963); l’amélioration moyenne est modeste face à la variation individuelle.

## Identité et complémentarité

À design et pénalité identiques, Ridge est linéaire en sa cible : `G_net = A+B` en arithmétique exacte. Les composantes externes ont des écarts types de 0,2398 pour `A` et 0,0419 pour `B` en unités log; leur corrélation vaut −0,073. `G_net` est surtout corrélé à `A` (0,985), tandis que `B` est corrélé à la remise observée à 0,332. Cela décrit des signaux différents, sans prouver une valeur intrinsèque ou un effet causal. Le maximum de `|G_net−A−B|` sur les prédictions externes moyennées est 1,41e−5. Les ajustements séparés LSQR sont approchés; les écarts ne sont pas nuls en précision finie.

Les contrôles internes ont respecté le seuil numérique de 1e−3 sans modifier les paramètres historiques. Les maxima détaillés du dernier pli sont 4,61e−5 (auxiliaire externe de construction) et 2,50e−5 (interne). Les maxima détaillés des quatre premiers plis n’ont pas été persistés avant la reprise; leurs assertions ont toutes réussi. Les maxima externes moyennés par pli sont conservés dans [p20a_analysis.json](p20a_analysis.json).

## Diagnostic de reproduction S5

Le premier essai a échoué au contrôle de parité. Sur le seul pli 1, la version historique calcule `log(P * (1−Y/100))`; la première version locale utilisait `log(P)+log1p(−Y/100)`. Ces expressions sont égales algébriquement, mais leur arrondi diffère et LSQR s’arrête à tolérance finie. Avec mêmes designs, plis et régularisations, l’écart maximal de marge OOF était 3,70e−5. Le mécanisme exact de l’arrêt LSQR n’a pas été journalisé; la sensibilité numérique est observée, pas une mesure des itérations du solveur.

| Étape, ancien chemin contre produit historique | Écart absolu maximal |
|---|---:|
| Marge auxiliaire d’apprentissage OOF | 0,0000370 |
| Marge auxiliaire de validation | 0,00000804 |
| Matrice dense de validation | 0,00000804 |
| HGB principal, avant correction | 1,38267 point |
| HGB internes OOF / résidus du correcteur | 4,35409 points |
| Correction résiduelle | 1,34627 point |
| Prédiction finale | 1,85241 point |

Le chemin reproduisant l’expression historique donne un écart final **nul** avec le lanceur S5 canonique sur le pli contrôlé. La correction est de conserver l’ordre des opérations historique et d’appeler directement le lanceur canonique pour le témoin; aucun hyperparamètre n’a été modifié. [Trace](p20a_parity_fold1_trace.json) et [tableaux](p20a_parity_fold1_trace.npz). Les tentatives interrompues restent documentées dans [ATTEMPT_01_DIAGNOSTIC.md](ATTEMPT_01_DIAGNOSTIC.md) et [ATTEMPT_02_PARTIAL_FOLD1.json](ATTEMPT_02_PARTIAL_FOLD1.json).

## Protocole, coût et limites

Les cibles externes sont masquées avant les appels. Les composantes Ridge et les prédictions du modèle de base du correcteur sont reconstruites dans les sous-plis correspondants. Aucun monkeypatch ni état global de prédiction n’est partagé entre configurations. Les données d’entrée sont officielles; aucune partition 8173/9029, donnée externe ou modèle préentraîné n’a été utilisé.

Le passage complet a pris **836,5 s** (13 min 56,5 s); diagnostic S5 **92,9 s**, analyse auxiliaire et bootstrap **6,2 s**. Avec les tentatives interrompues et diagnostics précédents, le calcul cumulé est estimé à environ **19 min 47 s**, hors petites durées de démarrage et de lecture. Les plis sauvegardés ont été repris sans réentraînement. Le champ de pli des premiers points de contrôle était écrit dans l’ordre des blocs; les prédictions étaient bien indexées par annonce. L’archive finale est alignée par `fold_id` recalculé et vérifiée par les scores par pli.

Pour reproduire dans une copie de travail sans sorties P20-A : `python -B -m research.campagne_p20.run_p20a`, puis `python -B -m research.campagne_p20.analyze_p20a`. Un point de contrôle existant est repris automatiquement. [Protocole](PROTOCOLE_P20_A.md), [corrections](CORRECTIONS_METHODOLOGIQUES.md), [résultats](p20a_summary.json), [plis](p20a_fold_scores.csv), [prédictions](p20a_oof_aligned.npz).

Les partitions de développement ont déjà servi à la recherche au fil des campagnes. L’IC ne corrige pas cette sélection historique; aucune confirmation réservée n’a été consultée. Ne pas lancer P20-B/C ni soumettre ce candidat sans nouvelle décision.
