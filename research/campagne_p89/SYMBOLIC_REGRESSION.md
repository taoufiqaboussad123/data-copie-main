# P89 — Régression symbolique

## Nouveauté et portée

L'audit textuel des historiques disponibles n'a trouvé aucun essai de PySR/gplearn ni de régression symbolique déclarée. En revanche, prix relatif, modèles de marché, ratios et prix net ont été abondamment explorés dans P2/P5/P7/P23/P30/P36/P54/P68/P76-P80/P84. P89 n'a pas repris ces modèles. Il a évalué une seule bibliothèque parcimonieuse de degré 1–2 : `log(prix)`, âge, `log(km)`, indicateur de km manquant, indicateur de prix ferme, interactions et deux ratios bornés.

## Défaut détecté et correction

La version v1 a prédit zéro sur les prix fermes, en reprenant une convention issue d'une ancienne branche plutôt que la baseline P83 T4. L'audit segmentaire montre que la MAE T4 sur ce groupe est 1,998 et que les erreurs ne se réduisent pas à une prédiction imposée à zéro. La v1 n'est donc pas une comparaison valable de la famille symbolique contre T4. Son code et ses sorties restent conservés dans `pilot_v1/`, avec l'étiquette `protocol_invalid_v1` dans le CSV des résultats.

L'amendement `PROTOCOL_AMENDMENT.md` corrige uniquement ce défaut : v2 apprend sur toutes les lignes et utilise `price_firm` comme indicateur. Les cinq plis P83 seed 84471613, GroupKFold vendeur à trois plis en interne, métrique, alpha L1 {0,001; 0,01; 0,1; 1}, bibliothèque continue et imputation/standardisation internes restent inchangés. L'amendement intervient après le résultat v1; v2 est donc explicitement **exploratoire post-découverte**, pas une confirmation indépendante.

## Résultats v2

| Pli | T4 MAE | Formule médiane MAE | Gain T4 – formule |
|---:|---:|---:|---:|
| 1 | 3,02949 | 4,47004 | -1,44055 |
| 2 | 2,72971 | 4,47282 | -1,74311 |
| 3 | 2,88116 | 4,35921 | -1,47805 |
| 4 | 3,19039 | 4,74705 | -1,55666 |
| 5 | 2,89329 | 4,55920 | -1,66591 |
| **OOF total** | **2,94481** | **4,52166** | **-1,57686** |

L'IC bootstrap apparié par vendeur du gain T4 moins formule est **[-1,67049; -1,48255]**. Tous les plis perdent. L'alpha choisi atteint encore la borne minimale 0,001 dans les cinq plis. La formule v2 perd sur les prix négociables, les prix fermes, km présent/absent et la cellule ancien négociable sans km. Elle n'améliore aucun sous-groupe d'intérêt; détails dans `symbolic_v2_segment_results.csv`.

## Décision

**Abandon de cette famille symbolique comme prédicteur.** La dégradation de v2 est nette même après correction du protocole. Aucun nouveau tuning, aucun ajout à T4 et aucune recherche libre PySR sur ces mêmes plis. Le résultat rejette cette bibliothèque et son modèle quantile, pas toute expression mathématique concevable. V2 est un dépistage exploratoire post-découverte, et non une preuve indépendante.

Reproduction : `python -B -X utf8 research/campagne_p89/symbolic_quantile_pilot_v2.py`. OOF : `symbolic_v2_median_oof.csv`; résultats et coefficients : `symbolic_v2_pilot_results.json`; plis : `symbolic_v2_fold_results.csv`.
