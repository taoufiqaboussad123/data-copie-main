# P30 · relation inverse prix–remise

## Décision

**Conserver S9.** Le mélange inverse obtient **3,18609** de MAE OOF contre **3,09992** pour S9. Le gain est de **−0,08617**, avec **0/5** pli favorable et un intervalle simultané descriptif [−0,11096 ; −0,05387]. Aucun candidat ne passe les critères. La MAE Kaggle de S9 reste 3,01505.

[Préenregistrement](PROTOCOLE.md) · [Résultats complets](results.json) · [Segments](segments.csv) · [OOF alignées](oof_aligned.npz) · [Audit](audit.json) · [Archive P29](archive_p29.json).

## Diagnostic préalable

Sur les 3 041 négociables du premier train externe, les huit classes ont respectivement 629, 435, 304, 427, 488, 398, 256 et 104 observations. Les 498 annonces sans km sont réparties entre toutes les classes. Le [diagnostic](diagnostic.json) décrit les distributions de log-prix par classe et disponibilité du km. Elles se recouvrent largement. La corrélation de rang classe–log-prix vaut −0,110.

Dans les 1 420 lignes appartenant à des strates marque, modèle, cohorte et km manquant de taille au moins cinq, la corrélation de Pearson brute vaut −0,074 et celle après centrage par strate +0,201. Ce [contrôle descriptif complémentaire](diagnostic_supplement.json) a été calculé après l’évaluation, sans modifier le modèle. La composition compte. Une strate reste hétérogène et ces associations ne démontrent pas de causalité. Le coefficient brut initial est un Spearman, le coefficient centré un Pearson.

## Construction et hypothèses

Pour les négociables, un logit estime la masse à zéro. Un logit ordinal à rapports proportionnels estime les sept classes positives. Le prior utilise des variables techniques, vendeur et annonce sans prix. Un second modèle estime une densité Student à cinq degrés de liberté du log-prix selon la technique, la classe candidate et l’absence de km. Les effets de classe sont régularisés et le décalage de la classe zéro vaut zéro. Deux échelles sont ajustées selon l’absence de km.

Le posterior de chaque classe est proportionnel au prior multiplié par cette densité. Toutes les classes sont évaluées, puis normalisées en logarithme. La médiane utilise la distribution empirique des remises à l’intérieur de chaque classe, calculée sur le train du pli. La remise réelle de validation intervient uniquement dans l’évaluation. Les prix fermes conservent S9 dans toutes les variantes.

Le modèle suppose que, dans une classe, le prix ne dépend plus de la remise exacte une fois les caractéristiques prises en compte. Il suppose aussi que la densité de prix peut être décrite par la partie technique de X et le statut du km. Ce sont des approximations fortes. Le modèle direct de même famille reçoit le log-prix et ses interactions. Le témoin sans vraisemblance utilise le prior seul. I0 retire l’interaction classe × km absent. Le mélange principal donne 50 % à S9 et 50 % à l’inverse sur les négociables.

## Résultats

| Configuration | MAE OOF | Gain sur S9 |
|---|---:|---:|
| S9 | 3,09992 | — |
| Prior sans prix | 3,74104 | −0,64112 |
| Direct | 3,48770 | −0,38778 |
| Inverse I | 3,48108 | −0,38116 |
| Inverse I0 | 3,47230 | −0,37238 |
| I, prix tronqué aux quantiles 1/99 % dans la vraisemblance | 3,48330 | −0,38338 |
| Mélange S9 / I | 3,18609 | −0,08617 |
| Mélange S9 / direct | 3,21406 | −0,11414 |

| Pli | S9 | Mélange I | Gain |
|---|---:|---:|---:|
| 1 | 3,28718 | 3,39578 | −0,10860 |
| 2 | 3,09799 | 3,18610 | −0,08811 |
| 3 | 3,00843 | 3,08788 | −0,07945 |
| 4 | 2,94090 | 2,98109 | −0,04019 |
| 5 | 3,16510 | 3,27961 | −0,11450 |

| Contraste, gain positif favorable au premier | Gain | Plis favorables | IC simultané descriptif |
|---|---:|---:|---:|
| Mélange I / S9 | −0,08617 | 0/5 | [−0,11096 ; −0,05387] |
| I / direct | +0,00662 | 2/5 | [−0,03502 ; +0,08474] |
| I / prior | +0,25996 | 5/5 | [+0,20264 ; +0,33220] |
| I / I0 | −0,00878 | 1/5 | [−0,01742 ; +0,00234] |
| Mélange I / mélange direct | +0,02797 | 3/5 | [−0,00159 ; +0,06272] |

Les 10 000 tirages bootstrap rééchantillonnent les cinq blocs de plis appariés, avec correction Bonferroni sur les cinq contrastes. Les apprentissages se chevauchent et cinq blocs donnent une incertitude fragile. Les intervalles restent exploratoires. Aucun regroupement individuel par vendeur n’a été réalisé. Les partitions ont déjà servi dans les campagnes précédentes.

Le prix apporte un signal par rapport au prior seul. La factorisation ne démontre pas d’avantage robuste sur la formulation directe et le mélange principal se dégrade dans tous les plis. Le tronquage de la vraisemblance aux extrêmes change la MAE de I de −0,00222 point de gain, sur 75 négociables concernés. Il ne résout pas la perte globale.

L’interaction avec l’absence de km ne soutient pas la piste prévue. Sur les 492 anciens négociables sans km, I seul obtient 7,25163 contre 7,11220 pour I0 et 6,53854 pour S9. La règle d’abandon d’Astra conduit à ne pas poursuivre cette formulation. [Bins de calibration](calibration_bins.csv) · [Contrôles numériques](audit.json).

## Calibration et segments

Sur 3 794 négociables, le log-loss multiclasses de I vaut 1,69574 contre 1,69284 pour le direct. Les Brier multiclasses valent 0,76815 et 0,77032. Pour la médiane de I, 39,91 % des réponses sont strictement inférieures et 53,14 % inférieures ou égales. Les masses ponctuelles expliquent cet intervalle autour de 50 %.

Dans le diagnostic de densité, la classe réelle sert uniquement à noter la vraisemblance après prédiction. Pour I, 11,36 % des prix ont un PIT inférieur à 5 % et 10,73 % supérieur à 95 %. La couverture centrale atteint 77,91 % pour une cible de 90 %, ce qui suggère une densité trop étroite ou mal spécifiée. Le NLL moyen sur le log-prix est −0,01771 avec interaction et −0,00963 sans interaction. Une densité continue peut donner un NLL négatif.

| Segment | n | S9 | Mélange I | Gain |
|---|---:|---:|---:|---:|
| Négociables | 3 794 | 3,44858 | 3,56214 | −0,11356 |
| Anciens négociables sans km | 492 | 6,53854 | 6,70121 | −0,16267 |
| Km absent | 816 | 5,65121 | 5,72922 | −0,07801 |
| Professionnels négociables | 1 435 | 3,29786 | 3,37034 | −0,07248 |
| Particuliers négociables | 2 359 | 3,54026 | 3,67881 | −0,13855 |
| Prix fermes | 1 206 | 2,00307 | 2,00307 | 0 |

## Coût et contrôles

Le pilote technique interne 80/20 a été exécuté dans le premier train externe. Les deux premiers essais ont échoué à la limite d’itérations du solveur de prix. Leurs sources et journaux restent dans `attempt_1` et `attempt_2`. Le troisième utilise une optimisation pondérée itérative de la même vraisemblance. Aucun résultat externe n’était disponible lors de cette correction. L’estimation prudente du pilote réussi était de 73,4 s au total, avant ajout des essais échoués.

Les délais du processus, essais échoués compris, totalisent **45,55 s**. Les cinq plis ont pris 22,0 s dans le processus de calcul. Le plafond forcé était de 2 700 s, avec marge pour les autres contrôles. Les analyses et démarrages ne sont pas tous inclus dans le temps interne.

L’[audit](audit.json) reconstruit exactement les probabilités, médianes et mélanges archivés. L’erreur maximale de normalisation est 8,9 × 10⁻¹⁶. Les supports empiriques sont vérifiés dans les trains correspondants. Les fichiers `params_*.npz` contiennent les coefficients et transformations, `fold_*.npz` les sorties et `fold_*.json` les diagnostics numériques. Dans `oof_aligned.npz`, les prédictions couvrent les 5 000 lignes dans l’ordre `idx`. Les tableaux de probabilités et densités couvrent seulement les négociables dans l’ordre `flex_idx`.

La prédiction ne reçoit aucune remise réelle. Les classes observées servent à l’apprentissage ou au calcul des scores après prédiction. Les transformations et supports sont ajustés dans chaque train externe. Aucun modèle préentraîné ni donnée externe n’a été utilisé. Les partitions 8173 et 9029 restent réservées. Aucun envoi, opération Git ou P31.

Pour reproduire dans une copie de travail sans sorties P30, utiliser `.venv-windows/Scripts/python.exe` et lancer successivement `diagnostic.py`, `execute.py pilot`, `execute.py full`, `analyze.py` et `audit.py`. Les entraînements refusent d’écraser leurs sorties existantes. `diagnostic_supplement.py` est descriptif et a été ajouté après l’évaluation. Les empreintes figurent dans le manifeste P30.
