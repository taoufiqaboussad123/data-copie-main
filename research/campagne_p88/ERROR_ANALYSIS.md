# P88 — Structure des erreurs sur T4

## Source et précautions

Diagnostic calculé sur les OOF P83-quater complètes, séparément pour les graines 84471613 et 84471614. Les erreurs sont `discount - T4`; part d’erreur = somme des erreurs absolues du groupe / somme totale. Les groupes se recouvrent, sauf les segments qui forment explicitement une partition. Les deux partitions réutilisent les mêmes lignes. Les fichiers détaillés sont `error_segments_p83_*.csv` et `error_diagnostics.json`.

## Populations qui portent la perte

| Segment disponible au test | n | MAE T4 seed 1 | Part erreur seed 1 | MAE T4 seed 2 | Part erreur seed 2 |
|---|---:|---:|---:|---:|---:|
| Négociables | 3 794 | 3,24571 | 83,63 % | 3,25946 | 83,71 % |
| Km présent | 4 184 | 2,43619 | 69,23 % | 2,45553 | 69,55 % |
| Particuliers | 2 957 | 3,30121 | 66,30 % | 3,28397 | 65,74 % |
| Anciens (≤2011) | 1 906 | 4,26299 | 55,18 % | 4,25619 | 54,92 % |
| Récents (>2011) | 3 094 | 2,13276 | 44,82 % | 2,15253 | 45,08 % |
| Km absent | 816 | 5,55270 | 30,77 % | 5,51261 | 30,45 % |
| Anciens négociables, km absent | 492 | 6,41211 | 21,43 % | 6,31267 | 21,02 % |
| Prix fermes | 1 206 | 1,99818 | 16,37 % | 1,99489 | 16,29 % |

Le bas quartile de prix porte environ 36 % de l’erreur absolue et la ville de Casablanca environ 24 % dans ces plis; les grosses contributions reflètent aussi les effectifs. Ces rangs ne démontrent pas de gain d’une correction locale. Le km absent et l’ancienneté ressortent à la fois par MAE et contribution, mais les effets se chevauchent : l’absence de km n’explique qu’une partie des pertes sur véhicules anciens et particuliers.

Les firmes ont 1 206 lignes et leur prédiction est conservée à la valeur S11/T3, expliquant leur identité de prédiction entre les trois variantes. Les négociables portent près de 84 % de la perte totale, principalement parce qu’ils représentent 75,9 % des lignes.

## Complémentarité et information disponible

S11 bat T4 sur environ 32,4 % des lignes, T3 le bat sur environ 35,3 %. Pourtant les corrélations de résidus S11/T3 sont élevées (0,929–0,933), et le mix global ne dépasse pas T4 de 0,001. Les features connues ne déterminent pas actuellement le gagnant de façon exploitable. La règle km manquant est le seul gate simple dépisté; son gain est <0,02 et incertain (voir Oracle).

La corrélation de Spearman entre désaccord absolu S11–T3 et gain observationnel Oracle est élevée (0,879–0,888), mais ce gain Oracle est construit avec la cible après observation et le désaccord augmente mécaniquement l’écart potentiel. Ce résultat n’établit pas que la direction de l’erreur est prédictible.

## Prix de marché, marque/modèle, géographie et vendeur

Les bilans P7, P23, P30, P36, P54, P68, P70 et P76–P80 documentent de nombreuses reconstructions de valeur, percentiles/comparables, courbes économiques, distributions locales et alternatives de concurrence. P77 trouve une relation faible entre dispersion des prix comparables et erreur absolue (corrélations autour de 0,06–0,07), mais pas de signal net sur le résidu signé. P78 note une faible couverture des correspondables stricts. P79 ne porte que sur le pli 1, avec des gains de quelques millièmes et intervalles couvrant zéro. P80 sélectionne rétrospectivement un groupe de 49 annonces.

P85 ne montre pas de stabilité du style de prix par vendeur. P86 observe une association descriptive âge/masse de remise mais le pilote de mélange perd en MAE. P84 invalide l’imposition de grilles monétaires. Il n’y a donc pas de feature économique ou vendeur nouvellement identifiée ici qui justifie de refaire une branche marché sous un autre nom.

Aucun correcteur résiduel n’a été entraîné dans P88. Tout correcteur devrait utiliser des résidus cross-fittés à l’intérieur du pli de train, puis être évalué sur l’externe. Une corrélation descriptive dans les mêmes OOF ne suffit pas.
