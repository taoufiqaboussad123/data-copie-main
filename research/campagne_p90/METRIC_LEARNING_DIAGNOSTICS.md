# P90 — Diagnostics d'apprentissage métrique

## Intégrité et compatibilité des plis

Le train comporte 5 000 IDs uniques, sans intersection train/test. Il n'y a aucun duplicat exact de toutes les features hors `id`, cible, message et vendeur; 701 lignes appartiennent néanmoins à 303 signatures véhicule répétées (marque/modèle/version/année/moteur/carburant/boîte). Ces annonces ne sont pas des doublons d'annonce et leurs cibles ne sont pas copiées.

Les plis externes P83 sont des KFold par lignes, pas des plis disjoints par vendeur : environ 39–42 % des lignes de validation ont un vendeur également vu dans le train, selon le pli. Pour conserver les comparaisons T4 appariées, P90 garde exactement ces plis; à l'intérieur, la sélection utilise GroupKFold par vendeur, et les voisins du même vendeur sont systématiquement retirés. Le `seller_id` n'est pas une coordonnée et n'entre pas dans les distances.

## Méthode

Un seul diagnostic de cinq plis P83 seed 84471613, réglage interne uniquement :

- **original_mixte** : variables numériques (prix log, âge, km log/manquant, moteur, puissance, photos, texte long/court, localisation, vendeur activité/ancienneté) robustement standardisées et discordances Gower des catégorielles; poids égaux aux blocs numérique/catégoriel.
- **économique** : prix log, âge, km log et absence de km.
- **catégoriel** : discordances sur marque, modèle, version, ville, vendeur-type, carburant, boîte, carrosserie, historique, origine, premier propriétaire, caractère ferme.
- **random** : 35 références choisies aléatoirement, en excluant le vendeur, contrôle sans structure des features.

Les paramètres externes de chaque espace sont choisis par CV vendeur interne parmi médiane uniforme k=15/35/75 et noyau gaussien k=35, h/d35=0,5/1/2. La distribution est empirique exacte, sans lisser les atomes. L'OOF de chaque ligne provient d'un bank externe sans la cible de cette ligne.


## Pilote de métrique supervisée (exploratoire, post-diagnostic)

Après les diagnostics classiques, le résultat initial avait satisfait la règle d'arrêt; l'amendement `SUPERVISED_METRIC_AMENDMENT.md` a néanmoins autorisé deux pilotes simples pour tester directement l'hypothèse centrale, sans élargir la recherche.

- **Objectif A, similarité continue** : métrique diagonale positive sur quatre variables économiques et sept discordances catégorielles. Elle minimise une perte quadratique régularisée entre distance pondérée et différence absolue de cible sur 30 000 paires entraînement à vendeurs distincts, avec normalisation et projection sur le simplexe.
- **Objectif B, médiane directe** : sélection interne, par MAE et GroupKFold vendeur à trois plis, entre 13 métriques positives très proches du poids uniforme. Le mélange conserve 80 % du poids uniforme; une petite pénalité resserre encore les poids. Aucun seuil de cible ou modèle externe n'est utilisé.
- Les deux utilisent k=35 et un noyau gaussien h/d35=1, fixés; voisinages sans annonces du vendeur de requête. Le test externe ne choisit aucun poids. B est réajusté uniquement dans le train du pli externe. Ces scores sont exploratoires car conçus après lecture des diagnostics.

| Pilote | Résultat OOF | Gain vs T4 | IC 95 % bootstrap vendeur | Plis gagnés | Corr. résidus T4 |
|---|---:|---:|---:|---:|---:|
| A — distances de cibles continues | 4.55034 MAE, gain T4-candidat -1.60553, IC vendeur [-1.76437; -1.46460], 0/5 plis gagnés, corrélation résidus avec T4 0.708 |
| B — sélection interne directe MAE | 3.96532 MAE, gain T4-candidat -1.02051, IC vendeur [-1.12622; -0.92417], 0/5 plis gagnés, corrélation résidus avec T4 0.825 |

Les deux perdent sur les cinq plis, et les intervalles de gain sont entièrement négatifs. A échoue aussi à traduire la similarité des distances-cibles en médiane locale précise. B fait mieux qu'A et que les espaces locaux naïfs, mais reste à plus d'un point de T4. Les tableaux de segments et les poids par pli figurent dans `SEGMENT_RESULTS.csv`, `supervised_metric_weights.json` et `supervised_metric_fold_results.csv`. Cette issue invalide l'hypothèse que ces métriques diagonales parcimonieuses rendent un voisinage local compétitif sur ces variables.

## Résultats OOF primaires

| Espace | MAE | Gain T4 – espace | Plis gagnés | Corrélation résidu signé avec T4 | IC 95 % vendeur du gain |
|---|---:|---:|---:|---:|---:|
| T4 | **2,94481** | — | — | — | — |
| Original mixte, sélection interne | 4,15400 | -1,20920 | 0/5 | 0,759 | [-1,33659; -1,07945] |
| Catégoriel, sélection interne | 4,20088 | -1,25608 | 0/5 | 0,776 | [-1,40408; -1,12155] |
| Économique, sélection interne | 4,81878 | -1,87398 | 0/5 | 0,698 | [-1,99150; -1,75686] |
| Random k=35 | 5,23090 | -2,28610 | 0/5 | 0,677 | [-2,45368; -2,14087] |

Les voisinages basés sur features battent le contrôle aléatoire d'environ 1,08 MAE, donc il existe une cohérence locale faible/modérée. Cette cohérence reste trop faible pour concurrencer T4; les trois distances perdent de plus d'un point, chaque pli et chaque groupe préspécifié. Le désaccord résiduel avec T4 n'est pas une complémentarité suffisante : corrélations 0,70–0,78.

## CDF des voisins et densité

| Espace | Brier P(Y=0) | Brier de base constant | Brier P(Y=0,3) | Brier de base constant | IQR moyen des cibles voisines | n_eff moyen |
|---|---:|---:|---:|---:|---:|---:|
| Original mixte | 0,16598 | 0,22967 | 0,09282 | 0,09665 | 7,77 points | 40,4 |
| Catégoriel | 0,14660 | 0,22967 | 0,09224 | 0,09665 | 7,99 points | 75,0 |
| Économique | 0,23036 | 0,22967 | 0,09572 | 0,09665 | 9,05 points | 75,0 |

La CDF locale améliore surtout l'estimation des masses ponctuelles, en particulier P(Y=0), mais ses voisins ont un IQR de 7,8–9,1 points. Prédire quelques masses mieux ne suffit pas à localiser le quantile 0,5 de toute la distribution. La taille effective du noyau reste large (40–75); réduire les voisins n'a pas été une solution validée.

Hyperparamètres choisis : original_mixte préfère le gaussien k35, h/d35=0,5 sur 4/5 plis et médiane uniforme k75 une fois; économique retient uniforme k75 sur 5/5; catégoriel retient uniforme k75 sur 5/5. Aucun choix ne produit un gain externe.

## Populations

Aucun espace sélectionné n'améliore T4 sur les populations fixées : négociables, anciens, kilométrage manquant, particuliers, quartile de prix bas ou anciens négociables sans km. Pour le meilleur espace original_mixte, les MAE OOF sont 4,60 vs T4 3,25 chez les négociables; 5,92 vs 4,26 chez les anciens; 6,81 vs 5,55 sans km; 4,82 vs 3,30 chez les particuliers; 5,84 vs 4,20 au bas quartile de prix; 8,01 vs 6,41 chez les anciens négociables sans km. Voir `adaptive_median_segment_summary.csv` et `SEGMENT_RESULTS.csv`.

## Décision avant toute métrique apprise

Le protocole préenregistré arrête une branche locale si tous les plis perdent de >0,05 contre T4 et aucun groupe cible n'a de gain stable. C'est le résultat observé, avec une perte globale de 1,21–1,87 et aucune amélioration segmentaire. Le premier diagnostic local a déclenché un arrêt précoce; les deux pilotes diagonaux additionnels ont ensuite confirmé l'échec (pertes OOF de 1,02 et 1,61 MAE, 0/5 plis). Une forêt honnête, un Siamese net et un correcteur local ne sont donc pas justifiés.

En conséquence, P90 n'entraîne ni objectifs de métrique A/B ni proximité honnête de forêt; il ne sélectionne donc pas artificiellement des poids après observation des plis externes. Aucune comparaison empirique « métrique apprise contre distance classique » n'est revendiquée. Le diagnostic dit que l'apprentissage additionnel n'est pas justifié; la famille supervisée reste non testée, pas prouvée impossible. Les prédictions OOF complètes et mesures sont archivées pour audit.
