# P71 — Synthèse pédagogique

La MAE est l’erreur absolue moyenne, exprimée en points de remise. Une
baisse est favorable. Les scores de deux campagnes ne se comparent
directement que si le témoin et les observations évaluées sont identiques.

| Étape | MAE locale | MAE publique Kaggle |
|---|---:|---:|
| S5, décote nette | 3,20607, confirmation P3 | 3,07324 |
| S7, moyenne S5/S6 | 3,15903, P12 | 3,05734 |
| S8, composantes et graines diversifiées | 3,15345, 170319 | 3,04037 |
| S9, 75 % S8 et 25 % P22 partagé | 3,09992, 220319 | 3,01505 |
| S11, S9 et voisinage adaptatif | 2,99084, 220319 | 2,90427 |

Les graines et protocoles changent dans ce tableau. Les différences locales
causales ne se calculent pas en soustrayant les lignes. Les comparaisons
appariées de chaque campagne figurent dans [le bilan](BILAN.md).

Le prix relatif donne un contexte économique au prix affiché. Le prix net
est reconstruit à partir de la cible d’entraînement. Le mélange de branches
peut réduire les erreurs lorsqu’elles se complètent. Le voisinage
géographique apporte le gain récent le mieux étayé. Il utilise uniquement
les annonces d’apprentissage, avec une correction réduite quand les voisins
sont peu nombreux.

Les deux pistes secondaires retenues sont P55 limité aux anciens
négociables sans kilométrage et les zones radiales de P48. Leurs gains
restent exploratoires. Aucun entraînement ni envoi n’est proposé comme
automatique. Les anciennes partitions de confirmation ont déjà été utilisées
dans P44 et restent hors de toute sélection nouvelle.

Les sources sont indexées dans [sources.json](sources.json). Pour
reconstruire cet index documentaire, exécuter `python -B
research/campagne_p71/index_sources.py` depuis la racine.
