# P88 — Rapport final d’audit, Oracle et pilote

## Résultat

Les artefacts extraits dans le dépôt ont permis de terminer l’audit et l’analyse Oracle. Les empreintes train/P83 et les IDs/indices des plis concordent; les dix plis P83-quater couvrent chaque observation exactement une fois par seed, avec validation disjointe du train du pli. Les matrices OOF, résidus et scripts reproductibles sont archivés dans `research/campagne_p88/`. Aucun bilan historique n’a été modifié.

## Conclusions principales

- La cible de 5 000 lignes est vérifiée : 1 787 zéros, 542 valeurs à 0,3, aucune valeur entre ces masses, 2 671 au-dessus; minimum 0 et maximum 39,4. `n_messages` est indisponible à 100 % dans le test et exclu.
- T4 demeure le meilleur OOF récent : 2,94481 et 2,95445 sur les deux seeds; gains archivés face à S11 de +0,05071 et +0,04018.
- Oracle qui choisit l’expert après observation de chaque cible : 2,45102 / 2,45568. Cette borne est irréalisable. Les résidus S11/T3 sont fortement corrélés (0,929–0,933).
- Le mix global LP donne un gain in-sample de seulement 0,00018 / 0,00052; sur 28 colonnes OOF historiques et dérivées, 0,00021. Pas de stacking global.
- Gate descriptif S11 si km absent, sinon T4 : gain +0,01066 puis +0,00333; IC vendeur [-0,00480; +0,02544] et [-0,01181; +0,01849]. Sous le seuil 0,02 et non confirmé.
- Le segment ancien négociable sans km (492 lignes) porte ~21 % de l’erreur T4. S11 est légèrement meilleur sur cette cellule dans les deux seeds, sans rendement suffisant pour un gate complexe.
- Le pilote ordinale partagé, fixé avant entraînement et évalué sur cinq plis, obtient 3,82677 vs 2,94481 pour T4; perte de 0,88196, IC bootstrap vendeur [-0,99513; -0,77696], 0/5 plis gagnés. La formulation est rejetée sans retuning.

Aucune amélioration vers 2,80 ou 2,70 n’est démontrée. La stratégie recommandée est de conserver T4 comme référence locale et d’arrêter les pistes Oracle/gating/ordinale testées. Une future campagne exige une hypothèse nouvelle et une validation imbriquée préenregistrée. Aucune soumission Kaggle n’a été faite.

## Livrables

- `AUDIT.md`, `ORACLE_ANALYSIS.md`, `ERROR_ANALYSIS.md`, `DISTRIBUTIONAL_REGRESSION.md`, `RESEARCH_PLAN.md`
- `EXPERIMENT_RESULTS.csv`, `ABLATION_RESULTS.csv`
- Scripts reproductibles : `prepare_oof_inputs.py`, `oracle_analysis.py`, `screen_known_feature_gate.py`, `error_diagnostics.py`, `ordinal_shared_cdf.py`, `inventory.py`
- Config et seeds : `ordinal_pilot_config.json`, seed validation 84471613, seeds modèle 884001–884005.
- Prédictions OOF : `oof_matrix_*`, `oracle_*/per_observation.csv`, `ordinal_shared_cdf_oof.npz`.
- Intégrité et tableaux : `input_integrity.json`, `oracle_model_metrics.csv`, `oracle_segment_metrics.csv`, `error_diagnostics.json`, `error_segments_p83_*.csv`, `ordinal_pilot_results.json`.

Le bootstrap conditionne sur les prédictions OOF fixes. Les deux seeds P83 réutilisent les mêmes annonces. L’Oracle observationnel, les poids optimisés sur leur propre matrice et le gate déterministe motivé après observation sont diagnostiques/exploratoires, pas des performances de production.
