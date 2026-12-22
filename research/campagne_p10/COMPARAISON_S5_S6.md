# Comparaison des soumissions Kaggle 5 et 6

Analyse descriptive uniquement, sans entraînement. Les prédictions sont alignées par `id`; les 3 000 identifiants sont uniques, communs aux deux fichiers et déjà dans le même ordre.

## Empreintes et égalité

| Fichier | SHA-256 |
|---|---|
| Soumission 5 — `decote_net` | `eb1240c1773aa6be554380bf872b6bad19db96cfab9d8fba3d8577303c2bbd92` |
| Soumission 6 — P10 rang 2 | `32e1ee2614d0f2c62dc5aede367390effe5f7ce921f644812cce64a837d5d462` |

L'empreinte de la soumission 5 correspond au manifeste gelé de la cinquième soumission. Celle de P10 correspond au SHA-256 conservé dans ses métadonnées.

Les deux séries n'ont pas les mêmes prédictions : **815 sur 3 000 sont identiques exactement (27,17 %)**; les **2 185 autres diffèrent**. Les nombres sont comparés après lecture numérique des CSV, dans l'ordre des identifiants.

| Statistique de `P10 − P5` | Valeur |
|---|---:|
| Moyenne des différences absolues | 0,67684 point |
| Médiane des différences absolues | 0,33614 point |
| Maximum des différences absolues | 6,77694 points |
| Moyenne signée | −0,05235 point |
| Médiane signée | 0,00000 point |
| Corrélation | 0,97468 |
| Moyenne P5 / moyenne P10 | 4,07151 / 4,01915 |

La corrélation élevée indique que les prédictions suivent largement le même ordre général, mais l'écart absolu moyen et les 2 185 lignes différentes montrent que P10 n'est pas une copie numérique de P5.

## Différences par segment

Les métriques de ce tableau décrivent les différences **entre prédictions**; elles ne mesurent pas l'erreur, car les remises réelles du test ne sont pas disponibles.

| Segment | n | Prédictions identiques | Différence absolue moyenne | Différence signée moyenne P10 − P5 |
|---|---:|---:|---:|---:|
| Prix négociable (`price_firm=0`) | 2 264 | 3,49 % | 0,89687 | −0,06937 |
| Prix ferme (`price_firm=1`) | 736 | 100,00 % | 0,00000 | 0,00000 |
| Vendeur professionnel (`dealer`) | 1 176 | 34,69 % | 0,54825 | −0,01950 |
| Vendeur particulier (`private`) | 1 824 | 22,31 % | 0,75975 | −0,07354 |
| Kilométrage manquant | 462 | 21,00 % | 0,93017 | +0,03458 |
| Kilométrage observé | 2 538 | 28,29 % | 0,63073 | −0,06818 |
| Année ≤ 2011 | 1 077 | 26,18 % | 0,90098 | −0,06043 |
| Année > 2011 | 1 923 | 27,72 % | 0,55131 | −0,04783 |
| Cellule modèle–année absente du train | 557 | 27,83 % | 0,70175 | −0,04775 |
| Cellule rare (1–4 annonces train) | 1 778 | 26,88 % | 0,68317 | −0,04305 |
| Cellule fréquente (5+ annonces train) | 665 | 27,37 % | 0,63906 | −0,08110 |
| Négociable, concessionnaire | 833 | 7,80 % | 0,77399 | −0,02753 |
| Négociable, particulier | 1 431 | 0,98 % | 0,96840 | −0,09373 |
| Négociable, kilométrage manquant | 367 | 0,54 % | 1,17095 | +0,04354 |

Les 736 annonces à prix ferme expliquent l'essentiel des prédictions exactement identiques : les deux pipelines imposent une remise nulle. Chez les annonces négociables, les prédictions diffèrent davantage; les particuliers ont la différence absolue moyenne la plus élevée parmi les deux types de vendeurs.

Les détails complets, y compris médiane et maximum par segment, sont dans [`submission5_vs_submission6_segments.csv`](submission5_vs_submission6_segments.csv).

## Vérification de la provenance P10

Les éléments concordent pour attribuer le CSV de la sixième soumission à **P10 rang 2**, plutôt qu'à une copie de `decote_net` :

- Les métadonnées identifient explicitement le candidat « P10 rank-2 covariate-adjusted model-year factorization + decote_net » et le rang `2`.
- Le SHA-256 du CSV correspond à celui des métadonnées P10; les empreintes train/test y correspondent également aux fichiers officiels locaux.
- Le script final [`prepare_rank2_submission.py`](prepare_rank2_submission.py) importe `ridge_factorized` du prototype P10 et l'appelle pour construire `marge_aux` sur le train et le test, puis dans les plis internes du correcteur.
- [`run_rank2_screen.py`](run_rank2_screen.py) déclare `RANK=2` et ajuste les facteurs de modèle et d'année. Le pipeline garde le HGB et le correcteur de `decote_net`, mais son auxiliaire `marge_aux` est bien remplacé par l'estimation factorisée.
- Les empreintes des scripts d'ajustement sont enregistrées dans [`submission5_vs_submission6_comparison.json`](submission5_vs_submission6_comparison.json).

Autrement dit, P10 partage le squelette prédictif de `decote_net`, mais la soumission 6 est bien la variante avec auxiliaire de factorisation rang 2; ce n'est pas la soumission 5 recopiée.

## Interprétation du score Kaggle identique

Selon le résultat communiqué, les deux soumissions ont obtenu **3,07324**. Un score MAE public identique à cinq décimales ne signifie pas que les prédictions sont identiques : Kaggle agrège les erreurs sur la moitié publique du test, puis affiche un score arrondi. Les différences peuvent s'annuler dans cette moyenne, et une partie des écarts porte sur l'autre moitié utilisée pour le classement privé. Sans les cibles cachées, on ne peut pas déterminer quelle variante est meilleure à partir de la seule comparaison des CSV.

Résultats calculés par [`compare_submissions5_6.py`](compare_submissions5_6.py). Aucun nouvel entraînement ni nouvel envoi Kaggle n'a été effectué pour cette analyse.
