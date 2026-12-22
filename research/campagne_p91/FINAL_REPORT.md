# P91 — Calibration distributionnelle spatiale exacte

**Statut : bloqué par le contrôle obligatoire de parité numérique.** Aucun score exact GP validé n'a été produit. Le gain exploratoire fourni (+0,05706165 MAE, 9/10 plis) reste une référence exploratoire, et non un résultat imbriqué confirmé.

## Exécution réelle

La copie instrumentée du script fourni a été exécutée avec `--exact` et les dix archives P83-quater-reprise comme source. La modification porte uniquement sur l'ordre du contrôle (avant le GP), l'affichage de la parité et la sauvegarde des CDF/GP par pli; la recette historique P28 et le seuil de parité de 1e-8 restent identiques. Le fichier original à la racine est préservé. Aucun réentraînement S11/T4.

Au premier pli (graine 84471613, pli 1), `p28.raw` a reconstruit une CDF P22. Le quantile au niveau PIT local archivé, avec les prix fermes conservés à S11, n'a pas reproduit T3.

| Contrôle | Valeur |
|---|---:|
| Seuil maximal autorisé | 0,00000001 |
| Écart absolu maximal T3 | 1,4486975273353533 |
| Écart absolu moyen T3 | 0,1541617395349419 |
| Observations divergentes | 535/1 000 |
| Divergence d'affectation de la masse 0 | 0 |
| Divergence d'affectation de la masse 0,3 | 0 |

Le script s'est arrêté sur `AssertionError: P83 CDF parity failed` avant de calculer le GP ou de modifier T3. La CDF reconstruite a été sauvegardée comme preuve de diagnostic exclusivement (`exact_run/cdf_84471613_1.npz`). Les neuf autres plis n'ont pas été lancés, car la condition nécessaire à la comparaison exacte n'était pas satisfaite.

## Analyse de reproductibilité

1. Les dix NPZ P83-quater-reprise ont les empreintes SHA-256 du fichier historique `verifications.json`. Les IDs, tailles et séparation des indices ont été contrôlés; T4 vérifie la formule 50/50 sur les dix plis. Les sources P83 contrôlées et les scripts P22/P28 correspondent aux empreintes documentées. Les quatre archives initiales P83-quater ne sont pas présentes dans leur dossier d'origine, mais leurs copies de reprise correspondent aux empreintes attendues.
2. L'environnement Python par défaut ne contient ni LightGBM ni CatBoost. Un environnement local existant compatible en dépendances a été identifié : Python 3.12.16, LightGBM 4.7.0, NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1, scikit-learn 1.9.1, CatBoost 1.2.10. Le manifeste P28 documente Python 3.13.15 et pandas 3.1.1; il documente les mêmes versions des quatre autres bibliothèques numériques mentionnées. L'environnement exact employé lors de P83 n'est pas attesté par ce manifeste P28. Il n'a pas été retrouvé localement.
3. Un second essai a repris l'ordre d'importation du travailleur historique P83-quater et son réglage LightGBM à quatre threads, sans réentraîner S11. Il a obtenu exactement les mêmes six composants de CDF (écart maximal 0,0 pour chacun) et le même échec de parité. La divergence est reproductible dans cet environnement. L'identité de la cause n'est pas établie : une différence d'environnement ou une dépendance historique non archivée reste possible. L'identité de l'affectation aux deux masses ne garantit pas l'identité des probabilités ni des quantiles de queue.
4. Les archives P83 disponibles contiennent S11, T3, T4, PIT du train externe, niveaux locaux, voisins et indices. Elles ne contiennent pas `p0`, `pm`, `q`, `lo`, `hi` ni les modèles P22 qui ont produit ces CDF. Un seul quantile local par observation ne permet pas de reconstruire la CDF complète; une substitution heuristique de la CDF échouerait donc à la définition de l'expérience exacte.

## Étapes 2 et 3 — non exécutées

La formule cible nécessite une CDF historique validée :

    T3_GP = Q_P22(x, u_GP(x))  (négociables; S11 pour les prix fermes)
    T4_GP = 0.5 * S11 + 0.5 * T3_GP

Sans parité, le gain de cette décision mélange potentiellement l'effet d'une nouvelle CDF et celui du GP. Aucun gain exact par pli, vendeur ou segment ne peut être attribué au GP. Les tableaux `PARITY_SEGMENTS.csv` et `parity_by_seller.csv` décrivent uniquement les écarts de reconstruction, pas des gains prédictifs. Les références T4 des dix plis sont conservées dans `EXPERIMENT_RESULTS.csv` avec cases GP/gain vides.

La correction conditionnelle complète du script exploratoire utilise `same_fold_calibration`, qui sépare les vendeurs **à l'intérieur de chaque pli externe historique** en entraînant la correction sur d'autres observations de ce même pli. Elle ne constitue pas une calibration imbriquée dans le train externe P83. Pour faire l'étape 3, il faudrait reconstruire les prédictions S11/T3/GP internes et les PIT correspondants exclusivement dans le train de chaque pli externe, puis ajuster les correcteurs à partir de ces prédictions internes. Aucune OOF aplatie n'a été réutilisée pour entraîner un correcteur P91.

## Reprise nécessaire

Deux moyens crédibles de lever le blocage :

- Récupérer les dix CDF externes originales P22 de P83, avec les champs `p0`, `pm`, `q`, `lo`, `hi`, `amount`, `idx` et idéalement `train_idx` et les IDs. Vérifier la reconstruction T3 sous les niveaux locaux archivés avant le GP.
- Récupérer l'environnement ayant produit P83 (versions exactes, dépendances, plateforme, sources) et reproduire numériquement la CDF externe. Le contrôle du pli 1 doit passer avant de lancer les neuf suivants.

Une fois la parité acquise, conserver les CDF par pli et les GP, comparer les MAE appariées aux dix T4, agréger par annonce avant bootstrap vendeur (les graines P83 portent sur les mêmes observations) et appliquer l'étape 3 uniquement en cas d'amélioration. Sans nouvel échantillon, ces analyses resteront exploratoires.

## Artefacts

- `p91_spatial_pit_calibration.py` : copie instrumentée du script fourni, appelée avec `--exact`.
- `retry_historical_import.py` : diagnostic indépendant de l'ordre d'importation.
- `report_parity.py` : diagnostics et contrôles des entrées, sans entraînement.
- `parity_diagnostics.json`, `retry_historical_import.json`, `source_integrity.csv`, `parity_rows.csv`, `PARITY_SEGMENTS.csv`, `parity_by_seller.csv`.
- `exact_run/cdf_84471613_1.npz`, `cdf_retry_historical_import.npz` : reconstructions locales non conformes à T3, à ne pas utiliser en tant que CDF P83 exacte.

Aucune donnée externe, aucun modèle préentraîné, aucun ID ni n_messages en tant que prédicteur, aucune relance P88–P90 et aucune soumission Kaggle. Aucun artefact historique modifié.
