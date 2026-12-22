# P90 — Médiane conditionnelle adaptative

## Résultat

Les médianes locales ont été évaluées comme modèles autonomes sur les cinq plis P83 seed 84471613. Les hyperparamètres choisis par GroupKFold vendeur interne n'ont jamais utilisé le pli externe. La CDF locale conserve exactement les atomes et les valeurs de cible observées. Même la meilleure variante, distance mixte avec noyau gaussien adaptatif ou kNN, atteint 4,15400 OOF contre 2,94481 pour T4; elle perd dans chacun des cinq plis. Le bootstrap apparié vendeur du gain T4 moins candidat vaut [-1,33659; -1,07945].

La proximité multivariée bat une sélection aléatoire de voisins (5,23090 MAE) et améliore le Brier de P(Y=0), mais les cibles restent très dispersées à l'intérieur du voisinage (IQR moyen ~7,8 points). Aucun segment préspécifié n'améliore T4. Les prédictions P0/P0,3 ne suffisent donc pas à donner une bonne médiane de la queue complète.

## Décision

**Rejeter le voisinage conditionnel adaptatif comme modèle autonome sur cette famille.** Ne pas tester alpha/blending avec T4 : l'écart est grand, les plis perdent 5/5 et la corrélation des résidus reste de 0,70–0,78. L'historique P7/P8/P20-C/P37/P54 explique pourquoi ces variantes proches étaient déjà à haut risque.

Le diagnostic démontre une certaine structure locale par rapport à des voisins aléatoires, mais pas de signal assez précis pour dépasser un modèle global enrichi comme T4. Aucun réglage supplémentaire ou campagne de correction locale n'est justifié sur ces plis réutilisés.

Artefacts : `adaptive_median_diagnostic.py`, `summarize_diagnostics.py`, `adaptive_median_oof.csv`, `adaptive_median_fold_results.csv`, `adaptive_median_summary.csv`, `adaptive_median_cluster_summary.csv`, `adaptive_median_calibration.csv`, `adaptive_median_density_summary.csv`, `adaptive_median_segment_summary.csv`.

## Vérification après métrique supervisée

Le pilote P90 post-diagnostic n'a pas trouvé de correction : la métrique par différences continues atteint 4,55034 MAE et la sélection directe sous MAE 3,96532, contre 2,94481 pour T4. Le second réduit la perte de la médiane locale classique, sans signal de gain T4 (0/5 plis; IC vendeur [-1,12622; -0,92417]). L'intégration/blending avec T4 est donc arrêtée. Voir `SUPERVISED_METRIC_AMENDMENT.md` et `supervised_metric_oof.csv`.
