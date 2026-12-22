# P99 — Archives et exécution

Extraire ce ZIP à la même racine que P92_P96_ALL_RESULTS.zip, P97_PACKAGE.zip et P98_PACKAGE.zip. Conserver le layout artifacts/data/{train,test,sample_submission}.csv, artefacts P83/T4, p95_work/p96_work/p97_work/p98_work et deliverables/P96/P97/P98. Ne pas écraser les candidats historiques. Le ZIP contient les scripts P99, les 55 blocs de prix hédonique, les OOF de toutes les variantes, le rapport, les décisions et les résultats. Il complète les archives précédentes.

Environnement : Python 3.12, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0. Aucune donnée externe.

Rejouer le candidat depuis les caches homologues :
```bash
python p99_work/p99_replay.py
```
Pour réentraîner les cinq experts sélectionnés depuis les features et non le cache de prédictions :
```bash
python p99_work/p99_replay.py --fresh
python p99_work/validate_replay.py
```

Pour recalculer les expériences sur les dix plis (budget conséquent) :
```bash
python p99_work/hedonic.py
python p99_work/structural.py
python p99_work/hotspot.py
python p99_work/tobit.py
python p99_work/risk.py
python p99_work/selection.py
python p99_work/calibrate_hedonic.py
python p99_work/generative.py
python p99_work/geo_tobit.py
python p99_work/geofield.py
python p99_work/evaluate.py
python p99_work/summarize.py
```
Reproduire le prix depuis les références nécessite de déplacer les caches hédoniques existants avant de lancer hedonic.py. Ne pas entraîner sur les cibles du test ni exploiter le classement public pour régler les poids. Voir les limites dans P99_REPORT.md.
