# P53 · Correction spatiale des résidus strictement imbriqués

## Décision

Conserver S11, référence Kaggle à 2,90427. P53 atteint 2,98868 en développement contre 2,99084 pour S11. Le gain de 0,00216 est faible et instable, avec un intervalle couvrant zéro. Aucune nouvelle configuration n’est retenue.

## Différence avec S11 et les expériences précédentes

S11 utilise les remises brutes de voisins géographiques pour corriger S9. P47 modifiait leurs poids économiques ou leurs groupes, P48 étudiait les zones et densités, P49 le temps. P51 a seulement décrit la corrélation des résidus. P53 utilise les erreurs de prédictions S11 calculées sur des annonces tenues à part. La correction est la médiane locale de ces erreurs, rétrécie vers zéro. Le témoin ville remplace la médiane locale par la médiane de ville.

## Validation

Sur chacun des cinq plis 220319, le train externe est séparé en trois quarts d’apprentissage et un quart de calibration par KFold interne de graine 530053 + numéro du pli. La recette S11 complète est reconstruite sur les trois quarts. Les résidus du quart tenu à part sont calculés après sa prédiction. Les auxiliaires et la correction géographique interne ne voient aucune cible du pli externe. Les résidus sont ensuite cherchés chez d’autres vendeurs de la même ville, jusqu’à 20 voisins à moins de 0,04°. La correction fixe vaut 0,5 × n/(n+5) × médiane des résidus. Les prix fermes et les annonces sans voisin restent inchangés.

Les prédictions S11 externes sont les archives de P45. La règle géographique S11 est reconstruite sur chaque pli et contrôlée à 10⁻¹⁰. Les résidus OOF historiques des autres plis ne sont pas réutilisés, car leurs modèles auraient pu voir les cibles du pli externe. Les tailles de bibliothèque sont plus faibles et les modèles internes sont entraînés sur 3 000 lignes au lieu de 4 000. Cette différence peut limiter la qualité des résidus transférés.

## Résultats

| Population | n | S11 | P53 local | Témoin ville | Gain local |
|---|---:|---:|---:|---:|---:|
| Toutes | 5 000 | 2,99084 | 2,98868 | 2,99339 | +0,00216 |
| Anciens négociables sans km | 492 | 6,35596 | 6,33491 | 6,36032 | +0,02105 |
| Professionnels | 2 043 | 2,48099 | 2,50516 | 2,48339 | −0,02417 |
| Particuliers | 2 957 | 3,34310 | 3,32274 | 3,34575 | +0,02036 |
| Km absent | 816 | 5,51447 | 5,50836 | 5,51596 | +0,00612 |

Un gain positif signifie une baisse de MAE. Les gains globaux par pli sont +0,01667, −0,00046, +0,00470, +0,00319, −0,01328. L’intervalle bootstrap apparié par vendeur à 95 % est [−0,01019 ; +0,01553]. Pour les anciens négociables sans km, il est [−0,02463 ; +0,06809], avec quatre plis favorables. Les particuliers gagnent sur cinq plis, mais les professionnels perdent en moyenne. Ces sous-groupes sont exploratoires.

Les intervalles utilisent 5 000 tirages de vendeurs, conditionnellement aux prédictions, sans correction de multiplicité. Les plis de développement ont déjà servi à plusieurs campagnes. La disponibilité d’au moins un voisin concerne 99,4 % des lignes, y compris les prix fermes, qui ne sont pas corrigés.

## Conclusion pédagogique

Des erreurs proches géographiquement peuvent partager une structure, mais une petite bibliothèque de résidus reste bruitée. Une corrélation observée entre erreurs ne garantit pas une réduction de MAE. Le gain des anciens sans km est compatible avec une dégradation comme avec une amélioration. Le témoin ville ne gagne pas globalement. Une segmentation supplémentaire après lecture de ces résultats demanderait une nouvelle autorisation et une validation distincte.

## Archives et coût

[Protocole](PROTOCOLE.md) · [Résultats](results.json) · [OOF alignées](oof_aligned.npz) · [Code](run.py). Les cinq fichiers `fold_*.npz` conservent les indices internes et les prédictions de calibration. Le calcul a pris environ 404 secondes, sous le plafond de 900 secondes. Reproduction depuis la racine avec `.venv-windows\Scripts\python.exe -B -m research.campagne_p53.run` dans une copie sans les sorties P53. Le script reprend les plis déjà sauvegardés.

Seules les données officielles ont été utilisées, sans `n_messages`. Aucune partition réservée, soumission Kaggle ou opération Git. S11 et ses fichiers restent inchangés.
