# P95 — Reproduction de la recette locale

Le package contient les modèles et les fonctions requises de P94. Les données officielles, archives P83 et prédictions P94 ne sont pas redistribuées ; conserver le projet et le package P94 précédents.

Environnement testé : Python 3.12.16, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0. Aucun LightGBM requis. P95 n'est pas la reconstruction exacte de T4.

Exemple Powershell, depuis le dossier extrait :

```powershell
python p95_run.py --root "C:\chemin\data-copie-main" --p94-oof-dir "C:\chemin\P94" --p94-candidate "C:\chemin\P94_candidate_not_submitted.csv" --output "C:\chemin\data-copie-main\research\campagne_p95" --workers 4 --predict
```

Sans --predict, validation seule. Fournir le dossier P94 contenant oof_84471613.csv et oof_84471614.csv, pas les OOF P95. Le dossier de sortie doit être neuf. Avec --predict, vérification des gains sur les deux seeds, de la borne bootstrap moyenne et du nombre de plis ; puis génération locale. Ne soumet jamais à Kaggle.

Le projet doit contenir data/train.csv, test.csv, sample_submission.csv, research/campagne_p83_quater_reprise/fold_{84471613,84471614}_{1..5}.npz, research/submission12/run1.npz. Les IDs, indices, cibles et identité T4 sont vérifiés. Les données de calibration sont formées en quatre sous-plis vendeur de 4 000 lignes de référence externe. Le coût est supérieur à P94 car les références sont recalculées dans les sous-plis.

P95 utilise 40 % du spécialiste de queue sur km absent ; si km présent et P94 >0,3, 40 % du modèle ordinal ancré sur (P94+T4)/2 ; sinon P94. Les poids sont exploratoires.

Contrôle ponctuel de la décision P95 réassemblée sur premier pli : écart max 5,23e-8 ; composant lognormal intermédiaire 2,85e-6. Voir le rapport.
