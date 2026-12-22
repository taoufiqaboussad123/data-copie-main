# P24 · boosting robuste et encodage catégoriel

## Décision

Conserver S8. Aucune variante P24 ne passe les critères préenregistrés. La meilleure variante individuelle, le boosting L1 avec one-hot, obtient 3,21309 contre 3,12259 pour S8. Le mélange prioritaire 50/50 obtient 3,15081 et perd sur les cinq plis.

## Méthode et contrôles

Le boosting LightGBM prédit directement la médiane des annonces négociables. Les prix fermes restent à zéro. Les représentations de marché et A/B sont reconstruites dans chaque apprentissage. Le boosting utilise 250 arbres, un taux de 0,04 et une mise à jour plafonnée à 2 points. Les six variantes croisent L1, lissage 0,5 et lissage 2 avec le one-hot seul ou enrichi de médianes hiérarchiques rétrécies. Les encodages supervisés sont hors pli dans chaque apprentissage.

Pour `r = prédiction − cible`, la dérivée de `sqrt(r²+δ²)−δ` vaut `r/sqrt(r²+δ²)` et la seconde dérivée `δ²/(r²+δ²)^(3/2)`. Les différences finies ont passé les contrôles avant entraînement. L’erreur maximale de gradient vaut 5,56e−9 et celle de courbure 2,00e−6 pour δ=0,5. Pour δ=2, elles valent 1,78e−10 et 3,15e−8.

Les cinq plis externes sont ceux de P22/P23, graine 220319. Le nombre de feuilles est choisi entre 7 et 15 sur trois plis internes. Les 30 choix ont retenu 15. La MAE interne moyenne de `l1_onehot` vaut 3,39999 à 7 feuilles et 3,34998 à 15. Celle de `smooth2_te` vaut 3,38998 et 3,36024. Les paramètres et les poids du mélange restent fixes hors de cette sélection interne.

## Résultats externes

| Modèle | MAE OOF | Gain vs S8 | IC simultané 95 % du gain |
|---|---:|---:|---|
| S8 | 3,12259 | — | — |
| L1, one-hot | 3,21309 | −0,09050 | [−0,12775 ; −0,05326] |
| Lissé 0,5, one-hot | 3,23636 | −0,11376 | [−0,16111 ; −0,06641] |
| Lissé 2, one-hot | 3,21498 | −0,09238 | [−0,14026 ; −0,04451] |
| L1, encodage hiérarchique | 3,24407 | −0,12148 | [−0,16721 ; −0,07575] |
| Lissé 0,5, encodage hiérarchique | 3,26262 | −0,14002 | [−0,19197 ; −0,08808] |
| Lissé 2, encodage hiérarchique | 3,23642 | −0,11383 | [−0,16573 ; −0,06192] |
| Mélange S8 / lissé 2 hiérarchique | 3,15081 | −0,02822 | [−0,05457 ; −0,00186] |

Les 5 000 tirages bootstrap appariés par vendeur couvrent simultanément les 14 contrastes prévus. Tous les candidats perdent contre S8 sur les cinq plis. Les intervalles sont conditionnels aux OOF et ne couvrent pas toute l’incertitude de réentraînement.

## Ablations

À encodage one-hot constant, le lissage 0,5 perd 0,02326 contre L1 et le lissage 2 perd 0,00188. Les deux intervalles corrigés incluent zéro. À encodage hiérarchique constant, le lissage 2 gagne 0,00765 contre L1, avec un intervalle [−0,03005 ; +0,04536].

Ajouter l’encodage hiérarchique perd 0,03098 avec L1, 0,02626 avec le lissage 0,5 et 0,02144 avec le lissage 2. Seule la première comparaison a un intervalle corrigé entièrement négatif. Le partage proposé n’améliore pas la généralisation dans cette recette.

## Segments et stabilité

| Segment | S8 | L1 one-hot | Prioritaire | Mélange |
|---|---:|---:|---:|---:|
| Modèle rare | 3,3846 | 3,4597 | 3,4813 | 3,4096 |
| Professionnels négociables | 3,3168 | 3,4317 | 3,4538 | 3,3529 |
| Particuliers négociables | 3,5732 | 3,6951 | 3,7311 | 3,6110 |
| Anciens | 4,4595 | 4,5567 | 4,5811 | 4,4867 |
| Km absent | 5,7151 | 5,7933 | 5,8058 | 5,7229 |
| Anciens négociables sans km | 6,5967 | 6,7320 | 6,6705 | 6,5797 |

Un modèle rare compte au plus cinq annonces marque–modèle dans l’apprentissage externe. Les segments sont descriptifs. Le modèle prioritaire a une corrélation de résidus de 0,9678 avec S8 et 0,9680 avec le mélange P22. Les erreurs de signes opposés avec S8 concernent 7,54 % des lignes. Cette complémentarité ne compense pas sa perte individuelle.

Une seconde graine de boosting du modèle prioritaire change les prédictions de 0,3057 point en moyenne et de 0,7996 au 90e percentile. Sa MAE vaut 3,23034. Cette mesure garde fixes les auxiliaires et la capacité sélectionnée.

## Coût et reproduction

Calcul réalisé en 244,5 secondes, sous le plafond de 30 minutes. [Protocole](PROTOCOLE.md) · [Contrôle des dérivées](derivative_check.json) · [Script](run.py) · [Encodage](encoding.py) · [Résultats et contrastes](results.json) · [Segments](segments.csv) · [Paramètres et choix internes](run_info.json). Les cinq fichiers `fold_*.npz` conservent les OOF. La référence S8 provient de l’archive P22 alignée sur les mêmes indices.

Aucune soumission, opération Git ou campagne P25. Les partitions 8173 et 9029 restent réservées.
