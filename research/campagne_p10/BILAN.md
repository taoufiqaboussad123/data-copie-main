# P10 — Factorisation matricielle covariable de la décote

Date : 14 décembre 2026  
Référence : `decote_net`, cible auxiliaire `lambda = 1`  
Protocole : validation croisée à cinq plis, graine `947123`  
Résultat : **rang 2 non retenu comme nouveau meilleur candidat**

## Question et hypothèse

Le Ridge de `decote_net` prédit le logarithme du prix net observé à partir des covariables et de termes linéaires/hiérarchiques déjà définis. P10 teste si ses résidus contiennent une structure supplémentaire à faible rang, partagée entre le modèle du véhicule et l'année d'immatriculation.

La variante ajoute au Ridge une interaction latente `u(modele) · v(année)`, apprise sur les résidus Ridge. Les vecteurs annuels sont pénalisés et lissés entre années adjacentes. Seul le rang 2 a été testé. Le rang 0 est le `decote_net` lambda 1 archivé par P9.

## Protocole et garde-fous

- Même protocole et mêmes cinq plis que P9, graine `947123` : 1 000 lignes OOF par pli.
- La référence P9 a été recalculée avec le comparateur figé sur chaque pli : **écart maximal des prédictions = 0** sur les cinq plis.
- Cible conservée : `log(prix) + log(1 - discount/100)`, soit lambda 1.
- Architecture `decote_net`, HGB, correction résiduelle, variables et hyperparamètres conservés. Le seul changement prédictif est l'estimation auxiliaire du prix net via le facteur latent.
- Les résidus Ridge utilisés pour ajuster les facteurs sont calculés hors pli. Dans chaque estimation auxiliaire, les prédictions d'apprentissage sont également OOF. La construction reste imbriquée dans les plis servant au correcteur résiduel.
- ALS : rang 2, 24 itérations, pénalités modèle `1,5`, année `1,5`, lissage temporel `3,0`. NumPy/SciPy et dépendances déjà installées; aucune installation.
- Modèle ou année inconnus : un modèle inconnu reçoit une interaction nulle (repli Ridge); les vecteurs d'année connus sont interpolés linéairement ou bornés aux extrémités. Aucun identifiant vendeur ni cible de test n'est utilisé.
- Uniquement les données officielles d'entraînement. Les graines réservées `8173` et `9029` n'ont pas été consultées.
- Temps de calcul rang 2 : environ **4 min 6 s** pour cinq plis. Le dépistage initial de deux plis a pris environ 2 min. Aucun entraînement sur les données de test, aucune soumission.

## MAE finale des remises

| Pli | Rang 0 `decote_net` | Rang 2 | Gain (rang 0 − rang 2) |
|---:|---:|---:|---:|
| 1 | 3,30814 | 3,23378 | +0,07436 |
| 2 | 3,15451 | 3,13755 | +0,01696 |
| 3 | 3,12632 | 3,11598 | +0,01034 |
| 4 | 3,19561 | 3,21003 | −0,01442 |
| 5 | 3,16224 | 3,19610 | −0,03386 |
| **OOF, 5 000 lignes** | **3,18937** | **3,17869** | **+0,01067** |

Le gain OOF moyen est modeste, inférieur au seuil de 0,03. Il n'apparaît que sur trois plis sur cinq. Le bootstrap apparié groupé par vendeur (3 086 groupes, 5 000 rééchantillonnages) donne un IC à 95 % de **[−0,01783 ; +0,04007]** : zéro appartient à l'intervalle. Environ **36,4 %** des lignes ont une perte absolue plus faible avec le rang 2.

## Qualité de l'estimation auxiliaire du prix net

| Mesure OOF sur `log(prix net)` | Rang 0 | Rang 2 |
|---|---:|---:|
| MAE | 0,15647 | 0,15576 |
| RMSE | 0,22547 | 0,22576 |
| Corrélation | 0,97364 | 0,97357 |

La MAE auxiliaire baisse de seulement **0,00070**, alors que la RMSE augmente légèrement et la corrélation baisse très légèrement. Ce résultat n'est pas une preuve de récupération de la valeur intrinsèque : la cible reste le prix net observé, et le faible changement de qualité auxiliaire ne donne pas un signal économique cohérent sur toutes les mesures.

## Cellules modèle–année et replis

Les catégories sont définies uniquement avec les comptes du pli d'apprentissage : absente `0`, rare `1–4`, fréquente `5+` annonces. Dans les plis de validation, la médiane du compte par cellule est **2**. Au total, 1 162 lignes ont une cellule absente, 3 114 une cellule rare et 724 une cellule fréquente.

| Cellule | n | MAE rang 0 | MAE rang 2 | Gain | Plis avec gain |
|---|---:|---:|---:|---:|---:|
| Modèle–année absente | 1 162 | 3,62793 | 3,57131 | +0,05663 | 4/5 |
| Rare (1–4) | 3 114 | 3,10848 | 3,11988 | −0,01140 | 3/5 |
| Fréquente (5+) | 724 | 2,83335 | 2,80151 | +0,03185 | 3/5 |

Chaque intervalle bootstrap par vendeur de ces trois segments recouvre zéro. Les cellules absentes s'améliorent de façon descriptive, mais l'incertitude reste importante. Parmi les cas absents, environ 191–220 par pli ont à la fois un modèle et une année présents dans l'apprentissage; ce sont les cas où l'interaction partagée/interpolée peut aider. Les modèles inconnus représentent 21–30 lignes par pli et reviennent au Ridge; aucune année de validation n'est inconnue dans ces plis.

## Segments de remise

| Segment | n | MAE rang 0 | MAE rang 2 | Gain | Plis avec gain |
|---|---:|---:|---:|---:|---:|
| Négociables | 3 794 | 3,56419 | 3,55012 | +0,01407 | 3/5 |
| Concessionnaires négociables | 1 435 | 3,37389 | 3,33376 | +0,04013 | 4/5 |
| Particuliers négociables | 2 359 | 3,67995 | 3,68173 | −0,00178 | 1/5 |
| Kilométrage manquant | 816 | 5,75619 | 5,76859 | −0,01240 | 2/5 |
| Kilométrage observé | 4 184 | 2,68876 | 2,67359 | +0,01518 | 3/5 |
| Prix ferme | 1 206 | 2,01020 | 2,01020 | 0,00000 | 0/5 |

Les intervalles bootstrap groupés par vendeur des segments concessionnaire, particulier, kilométrage manquant et kilométrage observé contiennent tous zéro. Le signal chez les concessionnaires est le plus intéressant, mais il n'est pas assez précis pour valider un modèle distinct.

## Conclusion et décision

Le rang 2 produit une baisse OOF ponctuelle de 0,01067, mais elle est inférieure au seuil pratique, instable entre plis et non confirmée par le bootstrap. L'amélioration auxiliaire est minime et contradictoire selon MAE/RMSE/corrélation. Les progrès apparents sur cellules modèle–année absentes et concessionnaires méritent une hypothèse ciblée ultérieure, mais leurs intervalles sont larges.

**Conserver `decote_net` (rang 0) comme référence; ne pas sélectionner le rang 2 pour une soumission. Ne pas essayer le rang 4**, car le rang 2 n'a pas démontré un gain global robuste et la règle P10 ne justifie donc pas cette dépense.

Le score Kaggle reste le score communiqué précédemment (3,07324). Les MAE de ce rapport sont locales OOF; aucune performance Kaggle du rang 2 n'a été mesurée.

## Fichiers

- `run_rank2_screen.py` : expérience complète P10, imbriquée et reproductible.
- `verify_p9_reference.py` et `baseline_parity_p9.json` : parité exacte rang 0 sur les cinq plis.
- `rank2_full_oof_predictions.npz` : prédictions OOF remise et prix net, rangs 0 et 2.
- `rank2_full_summary.json` : résumé global, par pli, bootstrap, segments et repli.
- `rank2_full_segments.csv` et `rank2_full_auxiliary.csv` : métriques détaillées.
- `rank2_screen_*` : sortie conservée du dépistage initial. Son score de remise est valide; sa colonne de qualité auxiliaire était NaN car elle a été calculée alors que les labels de validation étaient masqués. Les métriques auxiliaires finales corrigées sont dans `rank2_full_*`.

## Intégrité de la cinquième soumission

Les SHA-256 du modèle, des métadonnées et du CSV de la cinquième soumission correspondent toujours au manifeste officiel de référence. Aucun de ces fichiers n'a été modifié.

Après la rédaction de ce bilan, à la demande de l'utilisatrice, le candidat rang 2 a été envoyé sur Kaggle à partir de `submissions/submission_p10_rank2_decote_net_20261214.csv`. Référence Kaggle : `59881848`; sixième soumission au total, quatre soumissions restantes aujourd'hui. Le score n'était pas encore retourné par la commande d'envoi. Cet envoi ne change pas la conclusion de recherche : le rang 2 reste non concluant en validation locale. Aucun commit ni push n'a été effectué.
