# P98 — Code, résultats et caches

Extraire P98_PACKAGE.zip à la racine où sont déjà extraits P92_P96_ALL_RESULTS.zip et P97_PACKAGE.zip, et où se trouvent les données officielles et artefacts historiques selon leur layout habituel :
- artifacts/data/{train,test,sample_submission}.csv
- artifacts/research/campagne_p83_quater_reprise/fold_*.npz
- artifacts/research/submission12/run1.npz
- p95_work/features_*.npz, testfeatures_*.npz ; p96_work/market_*.npz, test_market_*.npz
- p97_work/{neural,moe,kernel}.py, refpred_v2_calibrated_*.npz ; deliverables/P96 ; deliverables/P97/oof_*.csv et candidate_not_submitted.csv

Environnement testé : Python 3.12.16, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0. Aucune donnée externe. Les chemins sont relatifs au dossier de l'archive, les scripts de replay ne lancent pas Kaggle.

Rejouer les deux candidats officiels P98 (à partir des caches inclus) :
```bash
python p98_work/selected.py
```

Contrôle de parité des trois modèles retenus sur un pli :
```bash
python p98_work/selected.py --validate
```

Pour réexécuter les expériences sur chaque pli (beaucoup plus coûteux) ou reconstruire les caches :
```bash
python p98_work/transfer.py
python p98_work/geo_latent.py
python p98_work/calibrate_transfer.py
python p98_work/censored_mixture.py
python p98_work/residual.py
python p98_work/calibrate_geo.py
python p98_work/evaluate.py
python p98_work/summarize.py
```

Les scripts de features réutilisent les fichiers déjà présents. Pour un recalcul, déplacer les caches existants dans un dossier de sauvegarde avant d'exécuter les scripts. Les archives contiennent les 55 blocs de transfert et 55 blocs spatiaux, les prédictions par variante sur les dix plis, les diagnostics, les métriques, les deux candidats test et les OOF finalisés. Le pack P98 complète les archives antérieures ; il ne les remplace pas. Consulter P98_REPORT.md, notamment les limites du protocole. Ne pas choisir un modèle ou ajuster des poids en fonction d'une série de soumissions publiques.
