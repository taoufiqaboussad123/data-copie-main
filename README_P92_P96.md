# P92–P96 — Archive complète pour reprendre dans Codex

## Résultat de référence
MAE moyenne des deux seeds, sur les mêmes 5 000 annonces (validation exploratoire).

| Modèle | MAE |
|---|---:|
| T4 | 2.949625 |
| P92 | 2.855445 |
| P93 | 2.795361 |
| P94 | 2.782366 |
| P95 | 2.751822 |
| P96 | 2.734970 |

Aucune soumission Kaggle réalisée dans ces expériences. Les cinq CSV candidats contiennent 3 000 lignes avec les IDs officiels, dans leur ordre d'origine. Les mesures ne constituent pas des scores publics Kaggle.

## Structure

- `deliverables/` : rapports, tableaux de résultats, candidats P92 à P96, scripts et packages d'origine (y compris le pilote exact P96-X NON exécuté). Chaque sous-dossier P93–P96 possède ses modules et son README.
- `p93_work/`, `p94_work/`, `p95_work/`, `p96_work/` : tous les fichiers de travail disponibles (résultats par variante et pli, OOF, logs, code, caches NPZ de caractéristiques, distributions et prédictions). Ces fichiers incluent les variantes qui ont échoué, les essais exploratoires et les sorties partielles ; la présence d'un fichier ne signifie pas que la variante a été validée.
- `results_consolidated/MAE_SUMMARY.csv` : tableau de scores harmonisé.
- `results_consolidated/MAE_BY_FOLD.csv` : mesures modèle par modèle sur les dix plis.
- `results_consolidated/OOF_ALL_MODELS_*.csv` : 5 000 annonces par seed, alignées par idx et ID, avec cible, pli, T4, P92, P93, P94, P95 et P96. P92 et P93 sont récupérés des OOF portables P93, pas réentraînés. Alignements et consensus des prédictions communes vérifiés.
- `MANIFEST_SHA256.csv` : chemins, tailles et SHA-256 des fichiers contenus (hors manifeste lui-même).

## Installation et utilisation

Décompresser dans un dossier temporaire, puis copier les dossiers souhaités vers la racine du dépôt local. Ne pas écraser automatiquement des fichiers historiques déjà présents. Les chemins relatifs d'origine sont conservés. Les dossiers de travail expérimentaux sont lourds : les caches NPZ servent à la reprise des expériences ; évitez de les versionner si votre dépôt a des contraintes de taille. Ne pas committer le ZIP lui-même.

Les runners portables (`deliverables/P93/p93_run.py`, etc.) acceptent la racine de votre dépôt d'origine via `--root`. Pour P92, voir `deliverables/P92_REPORT.md`. Pour P96, lire `deliverables/P96/README.md`. Les scripts de travail locaux qui utilisent ROOT/artifacts supposent une arborescence `artifacts/data/` et `artifacts/research/` ; elle doit pointer vers les CSV et archives historiques homologues dans votre dépôt.

Ce ZIP ne duplique pas les données brutes officielles, les archives historiques pré-P92, les environnements Python, ni les caches __pycache__. Vos données officielles et artefacts P83/submission12 restent des dépendances externes à cette archive. Les scripts historiques nécessaires à P96-X doivent exister dans le dépôt utilisateur. Les fichiers OOF de P92 originaux complets pour chaque variante n'étaient pas disponibles séparément ; les prédictions P92 retenues sont conservées dans les OOF consolidés et les résultats d'origine P92 sont inclus. Ne pas confondre le contrôle de parité P96-X (non exécuté) avec le contrôle du calcul du modèle P96 (réussi sur un pli avec features en cache).

## Limites

Les deux seeds partagent les 5 000 cibles, les plis externes historiques contiennent des vendeurs communs et la sélection des variantes est exploratoire. Pas de validation indépendante ni de promesse de MAE Kaggle. Aucun nouveau modèle n'a été entraîné lors de la création de ce ZIP.
