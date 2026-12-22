# P94 — Reproduction du candidat local

Le projet conserve le code P93 requis et ajoute champs de résidus de CDF, modèles ordinaux et pool conditionnel. Ce package ne contient pas les CSV officiels ni les archives historiques P83 ; utiliser le projet existant.
Python 3.12.16, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0 utilisés.

Depuis le dossier extrait :

```powershell
python p94_run.py --root "C:\chemin\data-copie-main" --output "C:\chemin\data-copie-main\research\campagne_p94" --workers 4 --predict
```

Le root doit contenir data/train.csv, test.csv, sample_submission.csv ; research/campagne_p83_quater_reprise/fold_{84471613,84471614}_{1..5}.npz et research/submission12/run1.npz. Tous les chemins sont résolus avant utilisation. Dossier de sortie neuf obligatoire. Sans --predict, validation seule. Avec --predict, CSV local seulement si le contrôle exploratoire est satisfaisant. Ne soumet jamais à Kaggle. Le cache facultatif doit être issu de la même recette, du même train et des mêmes archives ; éviter de réutiliser des caches non vérifiés.

P94 retenu : CDF et prédictions combinées, poids selon kilométrage manquant. Les résultats OOF fournis sont sur les 2 seeds historiques partageant 5 000 observations. Ils ne sont pas une validation indépendante.

La courbe d'apprentissage archivée est un diagnostic d'un modèle CDF compact, pas P94 complet.
