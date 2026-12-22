# P31 · complémentarité finale

## Décision

**Conserver S9**, 3,09992 en OOF et 3,01505 sur Kaggle. Aucun mélange ne satisfait le gain minimal de 0,03. Le meilleur mélange exploratoire, 75 % S9 / 25 % P29 masse séparée, atteint 3,09148, soit +0,00844 de gain. Son intervalle corrigé contient zéro et seulement trois plis sur cinq sont favorables. Aucune S10 n’est recommandée à ce stade.

## Inventaire et parité

Les 5 000 identifiants sont uniques. Les indices des cinq plis KFold 220319 concordent avec les blocs P22, P25-bis et P29. Les empreintes du train, des sources P26, du manifeste P30 et du manifeste S9 concordent. Les archives ne stockent pas toutes les cibles et les identifiants dans chaque bloc. Leur correspondance est vérifiée par les indices, l’ordre du train et son empreinte, ainsi que par les prédictions S8 et P22 communes. P28 reste exclue, sa validation est incomplète.

S9 effective vaut 0,75 S8 + 0,25 P22 partagé. P25-bis sélectionne alpha dans chaque train externe, avec 15, 5, 0,5, 1,5 et 1,5 dans les cinq plis. La sélection utilise deux plis internes et le HGB principal de la branche A comme approximation de coût. P26 adaptatif vaut 0,5 S8 + 0,25 P22 + 0,25 P25-bis sélectionné. Sa MAE ne décrit donc pas une configuration Ridge fixe.

La procédure finale historique de S9 applique `select(tr, 1)` sur les 5 000 lignes, graine 251001. Elle a choisi 1,5. Cette branche reproduit S8 à 3,55 × 10⁻¹⁵ près selon le contrôle archivé. Reproduire P26 avec cette même procédure sur toutes les données conduit donc à S9 à la précision numérique. Le mélange OOF S9/P26 contient 68,75 % S8, 25 % P22 et 6,25 % P25-bis sélectionné. Sur le train complet, cette dernière branche se confond avec S8. Son petit gain OOF ne se transpose pas automatiquement au fichier final.

Les modèles P29 « masse » et « tronqué » désignent ici leurs prédictions seules. Leurs mélanges historiques avec 75 % S8 figurent également dans le tableau. Les poids développés de chaque mélange sont dans `results.json`.

## Comparaisons

| Candidat | MAE | Gain vs S9 | Plis favorables | IC corrigé du gain |
|---|---:|---:|---:|---|
| S9 | 3,09992 | — | — | — |
| P26 adaptatif | 3,09403 | +0,00589 | 2/5 | [−0,00094 ; +0,01272] |
| P25-bis sélectionné | 3,11304 | −0,01312 | 1/5 | [−0,04339 ; +0,01714] |
| P29 masse seule | 3,20100 | −0,10108 | 0/5 | [−0,17952 ; −0,02264] |
| P29 tronqué seul | 3,19604 | −0,09612 | 1/5 | [−0,17257 ; −0,01967] |
| 75 % S9 / 25 % masse | 3,09148 | +0,00844 | 3/5 | [−0,01146 ; +0,02833] |
| 50 % S9 / 50 % masse | 3,10475 | −0,00483 | 2/5 | [−0,04445 ; +0,03479] |
| 75 % S9 / 25 % tronqué | 3,09193 | +0,00799 | 2/5 | [−0,01148 ; +0,02746] |
| 50 % S9 / 25 % masse / 25 % tronqué | 3,10389 | −0,00397 | 1/5 | [−0,04295 ; +0,03501] |
| 75 % S9 / 25 % P26 | 3,09797 | +0,00195 | 3/5 | [+0,00026 ; +0,00364] |
| Historique 75 % S8 / 25 % masse | 3,09463 | +0,00529 | 4/5 | [−0,00833 ; +0,01891] |
| Historique 75 % S8 / 25 % tronqué | 3,09516 | +0,00476 | 4/5 | [−0,00846 ; +0,01798] |

Gain positif signifie une baisse de MAE. Les intervalles sont des approximations normales issues de 5 000 tirages appariés de 3 086 vendeurs, corrigées par Bonferroni sur 11 contrastes. Les gains par pli et les intervalles exacts calculés sont dans [results.json](results.json). Les plis ont servi aux campagnes antérieures. Ces intervalles conditionnels aux OOF ne corrigent pas la sélection historique et ne constituent pas une confirmation indépendante.

## Complémentarité

Les résidus signés de S9 et de P29 masse ont une corrélation de 0,9289, contre 0,9314 pour le tronqué. Les signes sont opposés sur 6,98 % et 6,80 % des annonces. Les deux P29 sont très redondants entre eux, avec une corrélation de 0,9975. Ajouter les deux à poids élevés dégrade le résultat. Les erreurs absolues dépassent simultanément 5 points pour S9 et chacun des deux P29 sur 18,38 % des lignes.

Pour 75 % S9 / 25 % masse, le gain descriptif atteint 0,04275 sur les 816 annonces sans km et 0,02390 sur les 492 anciens négociables sans km. Il vaut +0,01795 chez les particuliers et −0,00533 chez les professionnels. Les segments se recouvrent et ne servent pas à sélectionner un modèle. Voir [segments.csv](segments.csv).

Les matrices de corrélation, les signes opposés, les erreurs communes et les ablations par retrait d’une branche avec renormalisation sont dans `results.json`. Pour le mélange masse à 25 %, retirer cette branche et renormaliser augmente la MAE de 0,00844. Retirer P22 et renormaliser l’augmente de 0,00168. Ces retraits ne sont pas des gains indépendants et ne s’additionnent pas.

## Reproduction et limites

Exécuter `.venv-windows/Scripts/python.exe -B -m research.campagne_p31.analyze` depuis le projet. Aucun entraînement n’est effectué. [OOF alignées](oof_aligned.npz) et [protocole](PROTOCOLE.md). Les comparaisons ne sont pas des scores Kaggle. Le meilleur mélange masse peut rester une piste secondaire, à confirmer sur des données réservées uniquement après autorisation. S9 et les partitions 8173 et 9029 sont préservées. Aucune soumission ni opération Git.
