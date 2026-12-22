# P15 — politique de correction avec abstention

## Hypothèse et protocole

P15 teste la troisième piste du [plan P12](../campagne_p12/PLAN.md) : une correction ne doit être appliquée que si son gain attendu en MAE est crédible. Pour chaque prédiction de référence `m`, les actions candidates sont `0, −3, +3, −7, +7`, après bornage de la prédiction entre 0 et 100.

Le dépistage utilise les prédictions OOF P12 50/50, la graine `947123` et les cinq plis P12. Dans chaque pli, les vendeurs du train extérieur sont séparés en deux groupes disjoints : une moitié apprend un arbre de profondeur 2 avec au moins 150 observations par feuille; l'autre moitié estime les gains appariés par action, avec bootstrap groupé par vendeur et retour à l'inaction si la borne inférieure simultanée n'est pas positive. La meilleure action constante est soumise au même contrôle de calibration.

Les variables de politique sont limitées aux prédictions de base, au prix relatif/prix estimé, au contexte de publication, au type de vendeur, à la complétude et aux indicateurs de valeurs manquantes. Les photos et descriptions sont relatives aux annonces du même type de vendeur et de la même cohorte de véhicules, calculées sans cible. Aucun `seller_id`, `n_messages`, identifiant de ligne, donnée externe ou modèle préentraîné n'est une variable prédictive. Les vendeurs ne servent qu'à séparer les moitiés et à estimer l'incertitude.

## Résultats

| Pli | P12 | Arbre à abstention | Action constante | Gain de l'arbre | Couverture |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,24467 | 3,24467 | 3,24467 | 0 | 0 % |
| 2 | 3,12514 | 3,12514 | 3,12514 | 0 | 0 % |
| 3 | 3,09546 | 3,09546 | 3,09546 | 0 | 0 % |
| 4 | 3,18197 | 3,18197 | 3,18197 | 0 | 0 % |
| 5 | 3,14793 | 3,14793 | 3,14793 | 0 | 0 % |
| **OOF 5 000 lignes** | **3,15903** | **3,15903** | **3,15903** | **0** | **0 %** |

Dans chaque moitié de calibration, aucune action non nulle ne satisfait la règle de borne inférieure bootstrap positive après prise en compte des actions et des feuilles. L'arbre et le témoin constant reviennent donc à `d=0` dans tous les plis. Le gain apparié observé et son IC bootstrap vendeur sont tous deux **[0 ; 0]**; aucune ligne n'est corrigée, donc aucun faux positif de correction n'est créé.

La conclusion est identique sur les segments prévus : négociables (n=3 794, MAE 3,52421), professionnels négociables (n=1 435, 3,32357), particuliers négociables (n=2 359, 3,64627), kilométrage manquant (n=816, 5,7375), anciens (n=1 906, 4,5083) et remises observées ≥15 % (n=517, 10,45024). Les MAE des politiques sont égales à P12, avec couverture nulle.

## Interprétation et limite

Le dépistage ne trouve pas de sous-groupe assez stable pour justifier une action de ±3 ou ±7 points, une fois l'incertitude par vendeur prise en compte. Le modèle choisit l'inaction partout. Cette expérience ne montre pas que toute règle de correction est inutile; elle indique que cette politique peu profonde et ces actions prédéfinies n'apportent pas de gain confirmé dans le dépistage.

Ce résultat est un **écran rapide**, pas une confirmation strictement imbriquée. Les prédictions P12 de base sont OOF pour chaque ligne, mais les modèles qui les ont produites peuvent avoir utilisé les cibles d'autres plis servant à l'apprentissage de la politique. Si une action avait été retenue, l'étape suivante aurait reconstruit les prédictions des deux modèles de base à l'intérieur de chaque pli externe avant de confirmer la politique. Comme le gain est exactement nul, cette validation de 25–55 minutes n'est pas justifiée par la règle de continuation P12.

## Décision et conservation

Arrêter P15 à l'écran, conserver P12 comme référence locale à **3,15903**, et ne pas poursuivre en validation complète. Aucun score public n'a été utilisé, aucune partition réservée 8173/9029 n'a été consultée, aucune soumission Kaggle, aucun commit ni push n'a été effectué. La préparation Git antérieure reste locale et non indexée.

Le script reproductible est [`quick_screen.py`](quick_screen.py). Les tableaux de plis, segments, prédictions du dépistage et bootstrap sont conservés sous [`run_oof_screen_20261214`](run_oof_screen_20261214/summary.json). Runtime mesuré : environ **1,9 seconde**.
