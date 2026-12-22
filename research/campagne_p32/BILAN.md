# P32 · CatBoost et valorisation économique

## Décision

**Conserver S9** à 3,09992 de MAE OOF et 3,01505 sur Kaggle. Aucun candidat P32 ne satisfait les critères. Le meilleur mélange CatBoost testé atteint 3,11705, soit une perte de 0,01713 point. Il perd sur les cinq plis. Aucune soumission n’a été effectuée.

## Audit historique

Les sources et résultats historiques sont recensés dans [history_inventory.json](history_inventory.json). Le script `kit/research_advanced_candidates.py` utilisait déjà CatBoost MAE, 500 arbres, profondeur 6, taux 0,04 et L2 5, avec prix de marché LightGBM et écart au prix affiché. Les caractéristiques de véhicule étaient en unités originales. Les composantes Ridge A/B et le prix net auxiliaire de S8 n’étaient pas présents. Les MAE CatBoost étaient 3,39045, 3,39175 et 3,38238 sur les protocoles 42, 2025 et vendeur, contre 3,31956, 3,34017 et 3,32932 pour HGB.

`kit/research_expert_algorithms.py` utilisait un expert CatBoost MAE de 700 arbres, profondeur 6, taux 0,04 et L2 5. Sa référence relative reposait sur les moyennes par modèle et année, sans prix net Ridge ni A/B. Ses MAE étaient 3,52731 et 3,52109 sur 42 et 2025. Une ancienne expérience multitâche utilisait aussi `n_messages` comme cible auxiliaire, avec 3,48301 sur 42. Elle n’est pas répétée. Les anciens scores portent sur d’autres plis et ne sont pas directement comparables à P32.

## Méthode

Les cinq plis 220319 sont ceux de S9. Les prédictions S9 ont été vérifiées contre l’archive P30. Les caractéristiques sont celles de P22, avec unités normalisées, prix de marché LightGBM, Ridge net et A/B, interactions vendeur. Le prix net est d’abord représenté par log(P), A et B. Un second passage ajoute explicitement log(P) − A − B et le log-prix de marché estimé. Cet amendement intervient après lecture du premier passage. Il est exploratoire.

Le HGB économique est une seule branche sans correcteur. CatBoost OneHot utilise les mêmes colonnes encodées comme HGB. CatBoost natif conserve les catégories et traite les valeurs manquantes selon ses règles. La différence couvre donc aussi le traitement des catégories manquantes. Les trois experts apprennent sur les prix négociables et prédisent zéro sur les prix fermes. Aucune entrée n’utilise `n_messages`.

Le pilote interne a pris 60,84 s. Le correcteur gagnait 0,01741, sous le seuil préenregistré de 0,02. Il n’a pas été évalué sur les plis externes. Le coût projeté a réduit la sélection à deux configurations `(profondeur, taux, L2)` de `(6, 0,05, 10)` et `(4, 0,05, 5)`. Deux plis internes sélectionnent le natif et le réglage choisi est partagé avec OneHot. Le premier passage choisit profondeur 6 au pli 1 et 4 aux autres. Le passage explicite choisit 4 aux cinq plis. Le contrôle fixe `(8, 0,03, 10)` a été ajouté avant lecture des scores externes. Le réglage `(6, 0,03, 5)` initial n’a pas été testé.

Les auxiliaires sont reconstruits dans chaque train, y compris les trains internes. Les cibles de validation externe restent masquées. Les deux passages partagent les mêmes plis et ne constituent pas deux confirmations indépendantes.

## Résultats

| Configuration | Prix implicite | Prix explicite |
|---|---:|---:|
| S9 | 3,09992 | 3,09992 |
| HGB économique | 3,19533 | 3,18657 |
| CatBoost OneHot | 3,25386 | 3,24199 |
| CatBoost natif | 3,23992 | 3,23485 |
| 75 % S9 / 25 % natif | 3,11840 | 3,11705 |
| 50 % S9 / 50 % natif | 3,14912 | 3,14673 |
| CatBoost natif profondeur 8 | 3,27875 | — |

Le meilleur mélange explicite perd 0,01713 point contre S9, avec un intervalle corrigé [−0,02912 ; −0,00514] pour son gain. La correction Bonferroni commune couvre 11 contrastes contre S9, avec 5 000 tirages appariés de 3 086 vendeurs. Les intervalles normaux sont conditionnels aux OOF et ne corrigent pas la sélection historique. Les résultats par pli et les intervalles figurent dans [combined_results.json](combined_results.json).

Le natif explicite est légèrement meilleur que OneHot, de 0,00714 point. Il reste derrière HGB et S9. Pour le natif implicite, la corrélation des résidus avec S9 vaut 0,9749 et les signes sont opposés sur 6,26 % des annonces. Le mélange ne tire pas assez profit de cette diversité. Les gains du natif explicite contre S9 sont −0,13668 sur les modèles rares, −0,16277 sur les anciens, −0,13941 sans km, −0,09333 chez les professionnels et −0,16367 chez les particuliers. Rare signifie moins de dix occurrences du couple marque-modèle dans le train externe.

Les détails sont dans [segments.csv](segments.csv), [résultats implicites](results.json), [résultats explicites](explicit/results.json) et les OOF des deux passages. Les comparaisons segmentées restent descriptives.

## Coût et reproductibilité

Le premier passage avec pilote a pris 331,33 s, le contrôle profondeur 8 a pris 181,87 s et le passage explicite 268,91 s, soit environ 782 s. Un premier démarrage a échoué sur l’import du module avant entraînement. Les analyses et démarrages restent largement sous le plafond de 1 500 s. Le passage explicite a été ajouté après observation des résultats initiaux, ce qui limite sa portée scientifique.

Dans une copie sans sorties P32, lancer `python -B -m research.campagne_p32.launch`, puis `research.campagne_p32.supplement`, puis `research.campagne_p32.explicit.run_explicit` avec `python -B -m`. Pour les analyses, lancer `research.campagne_p32.analyze`, le même module avec `--explicit`, puis `research.campagne_p32.combined`. Les scripts d’entraînement refusent d’écraser les plis existants.

S9, les anciennes archives et les graines 8173 et 9029 restent préservées. Aucune donnée externe, aucun modèle préentraîné, aucune recherche Internet, aucune soumission ni opération Git.
