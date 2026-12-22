# P101–P102 — reproduction incrémentale

Extraire le package à la même racine que les packages P92–P100 et les données officielles. Le package ne contient ni nouvelles données externes ni cibles test. Il inclut l'état complet de P101 (les 70 exécutions, soit sept familles × dix plis), les scripts et sorties P102, les résultats synthétiques, l'OOF et un CSV exploratoire. P100 reste la référence recommandée : le gain du nouveau candidat n'est pas confirmé.

Reconstituer les évaluations depuis sorties archivées:

```bash
python p101_work/checkpoint_eval.py
python p102_work/evaluate.py
python p102_work/oracle.py
```

Recalculer P102 (ne pas relancer si les fichiers de sortie alignés sont déjà disponibles):

```bash
python p102_work/boundary.py
python p102_work/fingerprint.py
python p102_work/hierarchical.py
python p102_work/jointtree.py
python p102_work/groupcheck.py
python p102_work/evaluate.py
python p102_work/oracle.py
```

Reconstruire le CSV exploratoire (nécessite les caches test P95–P100):

```bash
python p102_work/replay.py
python p102_work/replay_plus.py
```

Outils numériques: NumPy, pandas, SciPy, scikit-learn. Pas d'envoi Kaggle. Les deux seeds historiques contiennent les mêmes 5 000 annonces. Les prédictions de référence internes P100 sont des proxies, pas une reconstruction nested exacte : voir le rapport de limites.
