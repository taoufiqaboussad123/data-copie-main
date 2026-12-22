# P87 — Égalité affichée S11 et S12

## Conclusion

Les CSV soumis sont différents. Les empreintes et la reconstruction ne montrent aucune erreur d’export ou de mélange. Les deux scores publics affichés valent 2,90427. Sans les cibles du test, on ne peut déterminer pourquoi leurs pertes agrégées coïncident.

| Mesure sur 3 000 annonces | Résultat |
|---|---:|
| Prédictions identiques exactement | 847 (28,23 %) |
| Identiques à 10⁻¹² près | 878 |
| Différence absolue moyenne | 0,52789 point |
| Différence absolue médiane | 0,25982 point |
| Différence absolue maximale | 7,37503 points |
| Corrélation Pearson | 0,98443 |

Les 736 prix fermes conservent S11 à la précision numérique près. Les différences absolues moyennes atteignent 0,69950 chez les négociables, 0,82801 avec km absent et 1,06502 chez les 289 anciens négociables sans km. Voir [segments_test.csv](segments_test.csv).

## Intégrité et recette

Les SHA-256 correspondent aux manifestes historiques. Les identifiants sont uniques et dans le même ordre que le test. S12 reproduit exactement `run1.npz` et `run2.npz`. T3 est reconstruit exactement depuis les quantiles et niveaux archivés. L’écart maximal entre S12 et 50 % du CSV S11 + 50 % de T3 reconstruit vaut 3,55 × 10⁻¹⁵. Cet écart est compatible avec la précision numérique du S11 reconstruit.

Aucun indice d’un cache substitué, d’un arrondi global ou d’une copie de S11 n’a été trouvé. Les deux entraînements S12 archivés avaient produit les mêmes tableaux. Les comparaisons ne permettent pas de vérifier les cibles cachées.

## Cohérence avec la validation

Les différences absolues moyennes T4/S11 valent 0,56343 et 0,57732 sur les deux validations P83-quater, contre 0,52789 sur le test. Pour les anciens négociables sans km, elles valent 1,19321 et 1,28532 en validation, contre 1,06502 sur le test. Les ordres de grandeur sont proches. Cela ne prouve pas un gain de MAE sur le test.

Un score public affiché identique peut résulter d’améliorations et de dégradations qui se compensent, de différences sur la partie privée, ou de l’arrondi de l’affichage. Aucune ligne du sous-ensemble public n’a été recherchée.

## Précédent S5/S6

L’archive P10 rapportait 815 prédictions identiques sur 3 000, une différence absolue moyenne de 0,67684, une médiane de 0,33614, un maximum de 6,77694 et une corrélation de 0,97468. Le score de 3,07324 pour les deux avait été communiqué à l’époque. La liste Kaggle observée lors de l’envoi de S12 affichait toutefois 3,07458 pour la référence 59881848 de P10, contre 3,07324 pour S5. L’égalité historique rapportée reste donc incertaine.

## Archives

[Résultats](results.json) · [Scores publics](public_scores.json) · [Script](diagnostic.py). Aucun entraînement, accès externe, envoi ou opération Git.
