# P100 — Archive incrémentale et reproduction

Extraire cette archive à la même racine que les packages P92–P99. Elle ne remplace pas les archives antérieures. Pré-requis : artifacts/data/{train,test,sample_submission}.csv, features historiques P95–P98, caches P99, OOF et candidat P99. Layout inchangé, scripts en p100_work/, livrables en deliverables/P100/.

Versions exécutées : Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0. Pas de données externes ni de dépendance GPU. Les scripts limitent les threads BLAS à un par processus.

À partir des sorties test archivées, recréer les deux candidats (aucun envoi Kaggle) :
```bash
python p100_work/replay.py --finish
python p100_work/summarize.py
python p100_work/validate.py
```

Recalcul des expériences (budget conséquent) :
```bash
python p100_work/spatial.py
python p100_work/pressure.py
python p100_work/inverse.py
python p100_work/modulated.py
python p100_work/fieldgate.py
python p100_work/ablation.py
python p100_work/converge.py
python p100_work/converge2500.py
python p100_work/hard.py
python p100_work/summarize.py
python p100_work/replay.py
python p100_work/extra_test.py
python p100_work/replay.py --finish
python p100_work/validate.py
```

Le replay test complet prépare d'abord les anomalies et les autres experts, extra_test prépare les deux experts définitifs à budget long et cas difficile. La validation réentraîne les trois experts sélectionnés sur un pli depuis les features gelées ; ne reconstruit ni T4 ni la totalité des features historiques. Lire les limites du rapport avant toute décision.
