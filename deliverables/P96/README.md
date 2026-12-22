# P96 — relancer dans Codex

Archive : modules P95 nécessaires + market_features.py + market_models.py, scripts P96 / P96-X, P96_RESULTS.csv, résultats par pli et segment, OOF des deux seeds, rapport et candidat local. Pas de données externes ni de n_messages.

Exécution P96 (remplacer les chemins) :
```bash
python p96_run.py --root CHEMIN_DU_DEPOT --p95-oof-dir CHEMIN_P95 --p94-candidate CHEMIN_P94.csv --p95-candidate CHEMIN_P95.csv --output NOUVEAU_DOSSIER_P96 --workers 4 --predict
```
Sans --predict, la commande ne produit que les validations. Le dossier output doit être nouveau. La racine du dépôt doit contenir data/train.csv, data/test.csv, data/sample_submission.csv, research/campagne_p83_quater_reprise/fold_{seed}_{fold}.npz et research/submission12/run1.npz. Les OOF P95, P94 candidat et P95 candidat sont les artefacts des étapes précédentes. Aucune commande n'effectue de soumission. Versions locales : Python 3.12.16, numpy 2.3.5, scipy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0.

## P96-X (priorité suivante ; non testé en exécution)
À lancer exclusivement dans l'environnement historique disposant du code P28/P83 et des dépendances d'origine. Préserver les archives. Utiliser le dossier P94 original (qui contient cdf_pool.py), pas ce dossier P96.
```bash
python -B p96_exact_pilot.py --root CHEMIN_DU_DEPOT --p94-dir CHEMIN_P94 --p95-dir CHEMIN_P95 --output NOUVEAU_DOSSIER_PARITE --parity-only
```
Si et seulement si parity.json indique pass, relancer avec un output différent sans --parity-only pour le premier pilote externe. Lancer ensuite le second seed sur un pli si le premier est prometteur, puis tous les plis avant d'envisager un candidat, sans optimiser sur le leaderboard. Ne pas substituer une autre CDF au contrôle de parité. Si la parité échoue : isoler la cause ou retrouver les CDF originales, ne pas annoncer une reproduction exacte.
