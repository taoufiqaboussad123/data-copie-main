# Mise à jour complète P97–P106 pour le dépôt Codex

Ce ZIP complète le précédent P92_P96_ALL_RESULTS.zip. Il rassemble tous les scripts, rapports, résultats par pli, OOF, candidats test déjà préparés, caches NPZ et logs disponibles de P97 à P106, en conservant les chemins relatifs utilisés par les scripts. Les dix caches graph_features de P103, nécessaires à P104/P105/P106 et absents du ZIP P103 individuel, sont également inclus. Aucun fichier de credentials, environnement virtuel, __pycache__, reçu interne ou archive ZIP imbriquée n'est inclus. Les packages individuels sont dépliés, pas répétés.

## Installation (ne pas écraser le dépôt)

1. Télécharger et extraire dans un dossier temporaire.
2. Copier les fichiers et répertoires dans la racine du dépôt qui contient déjà les fichiers P92–P96. Conserver exactement les noms p97_work, ..., p106_work, deliverables/P97, ..., deliverables/P106. S'ils existent, comparer avant de remplacer des fichiers; ne pas effacer d'historique.
3. Les scripts locaux attendent les données officielles en artifacts/data/train.csv, test.csv et sample_submission.csv, ainsi que les archives historiques en artifacts/research. Le dépôt initial utilise parfois data/ et research/. Faire pointer/dupliquer localement ces données et archives à l'emplacement attendu, sans modifier leurs octets. Les données brutes de compétition, archives pré-P92, anciens fichiers P92–P96 et environnements ne sont pas dupliqués dans cette mise à jour.
4. Ne pas pousser les archives ZIP et grands caches NPZ sur Git si le dépôt a des restrictions de taille ou de confidentialité; garder les caches localement pour reprendre les expériences. Les rapports, code et résultats CSV/JSON sont à conserver. Ne jamais publier les données compétition si règlement l'interdit.
5. Vérifier le manifeste MANIFEST_SHA256_P97_P106.csv. Les dizaines de sorties expérimentales non retenues font partie de l'audit; leur présence ne signifie pas validation.

## Meilleur candidat

P104 Transductive : deliverables/P104/P104_TRANSDUCTIVE_EXPLORATORY_not_submitted.csv. OOF historique 2.62802395. Le nom du fichier archive indique qu'il n'a pas été soumis par l'assistant ; l'utilisateur a déclaré avoir soumis cette variante (score public 2.67968, 5e sur la dernière capture). La variante inductive correspondante est disponible (OOF 2.63518705). Vérifier l'autorisation des covariables test avant utilisation transductive.

P105 / P106 : aucune amélioration probante, aucun CSV de soumission nouveau. P101 est exploratoire, le package commun P101/P102 contient ses fichiers. P106 nouvelle partition seller-disjoint, résultats spécifiques NON comparables directement aux anciens scores P104. La calibration diagnostic non imbriquée est explicitement non validante. Les archives de CDF P106 sont celles du nouveau modèle brut, pas les CDF historiques P83/P22.

## Reprendre la recherche

- Lire deliverables/P106/P106_REPORT.md et deliverables/P105/P105_REPORT.md.
- P106/P107 : exécuter deliverables/P105/p106_capture_cdf.py dans l'environnement historique du dépôt avec LightGBM. Ne pas contourner la parité.
- P107 benchmark local : deliverables/P106/p107_foundation_benchmark.py, avec group_folds.json. CatBoost et TabPFN (préentraînement uniquement si règlement/conditions le permettent) non exécutés ici. D'abord --pilot, puis 5 plis. Aucune soumission automatique.
- results_consolidated/MAE_SUMMARY_P97_P106.csv et OOF_ALL_P97_P106_<seed>.csv : historique harmonisé, alignements par idx/id/y/fold contrôlés. Deux seeds = mêmes 5000 annonces, pas 10000 indépendantes. P105/P106 conservent P104, pas de faux nouveau modèle.

Toutes les expériences historiques sont exploratoires. Aucune garantie de classement ou de score. Ne pas régler selon le leaderboard public.
