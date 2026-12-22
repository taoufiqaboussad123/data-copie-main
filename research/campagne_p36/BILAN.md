# P36 · Régression médiane à courbes partagées

## Décision

**Conserver S9.** Le mélange complet obtient **3,20188** contre **3,09992** pour S9 sur les cinq plis 220319. Il perd **0,10196** point et aucun pli n'est favorable. Sur les 492 anciens négociables sans kilométrage, il obtient 6,76616 contre 6,53854. Aucune configuration ne satisfait les critères. Aucun résultat Kaggle nouveau.

La diversification liée au manque de kilométrage améliore le modèle par rapport à son ablation sans ces interactions. Ce gain relatif ne suffit pas à dépasser S9 et ne démontre aucun mécanisme causal.

## Phase 0 · Contrôles

- Le segment P35 est reproduit avec année ≤ 2011, prix négociable et km absent. Il compte 492 annonces sur 5 000, soit 9,84 % des lignes et 20,7551 % de la somme des pertes S9. Sa MAE est 6,53854. Sa médiane de résidu Y − S9 vaut −0,10741 malgré une moyenne de +1,42297.
- La MAE globale S9 est 3,09991967. Les identifiants, indices et plis concordent avec P31 et les cinq archives P22. S9 vaut 75 % S8 et 25 % P22 partagé.
- A provient de la Ridge P20-A du log du prix affiché, alpha 1,5. B est la prédiction opposée du log de la fraction de prix après remise, avec le même design. D est le log1p du prix affiché moins sa référence LightGBM L1, via `validation.features`. A et D sont deux estimations distinctes, sans être des mesures indépendantes de valeur intrinsèque. Les OOF historiques ne sont pas injectées dans le nouveau train. Leurs équivalents sont reconstruits dans chaque pli.
- Les fichiers locaux fournissent le README et les CSV officiels. Le README renvoie à la page Kaggle pour le règlement et la description exhaustive. Aucune copie locale complète du règlement ni du dictionnaire n'a été trouvée. Aucune consultation Internet. [Contrôles et empreintes](audit.json).
- P4 et P11 ont étudié le kilométrage latent et son imputation, P19 l'écart de prix associé au manque de km, et P20-C une régression quantile à noyau. H1 teste une médiane directe avec courbes économiques partagées et interactions régularisées, sans imputer le km ni ajuster une correction à S9.

## Méthode

[Préenregistrement](PROTOCOLE.md) · [Corrections](CORRECTIONS.md) · [Code](model.py).

Dans chaque train externe, reconstruire A, B et D par cinq sous-plis. Les lignes du train disposent de références hors pli, et la validation reçoit la moyenne des références apprises sur le train. Aucune remise de validation ne sert aux auxiliaires. Les estimations, imputations des numériques, regroupements des modalités, nœuds et standardisations sont propres au train. La régression est ajustée uniquement sur les négociables. `n_messages` et ses dérivés sont exclus des prédicteurs. Les prix fermes conservent S9.

La matrice X comprend les variables économiques, les catégories et des charnières aux quartiles de l'année, log-km, A et D. W croise A, D et leurs charnières avec le manque de km, le vendeur professionnel et l'entretien non ou absent. Il ajoute les interactions manque de km avec vendeur, année et B. Le solveur dual projeté minimise la perte absolue moyenne avec pénalités 0,005 ‖β‖² et 0,05 ‖γ‖². Tous les paramètres ont été fixés avant la comparaison. Le témoin sans W et l'ablation sans interactions de M gardent l'effet principal du manque.

Les mélanges sont fixés à 50 % S9 et 50 % modèle P36 sur les négociables. Les trois contrastes principaux sont complet contre S9, complet contre sans M globalement et sur les négociables sans km. Bootstrap apparié de 10 000 grappes par vendeur puis marque–modèle, pondéré par annonce. Les bornes basses utilisent le quantile 0,05/6, correction de Bonferroni unilatérale pour trois contrastes et deux regroupements. Les bornes hautes du JSON sont descriptives.

## Résultats globaux

| Modèle | MAE | Gain sur S9 | Plis favorables |
|---|---:|---:|---:|
| S9 | 3,09992 | — | — |
| Médiane commune sans W | 3,40328 | −0,30336 | 0/5 |
| Courbes sans interactions de M | 3,40693 | −0,30701 | 0/5 |
| Courbes complètes | 3,38950 | −0,28958 | 0/5 |
| Mélange S9 et témoin | 3,20763 | −0,10771 | 0/5 |
| Mélange S9 et sans M | 3,20944 | −0,10952 | 0/5 |
| Mélange S9 et complet | 3,20188 | −0,10196 | 0/5 |

| Pli | S9 | Mélange complet | Gain |
|---|---:|---:|---:|
| 1 | 3,28718 | 3,39860 | −0,11142 |
| 2 | 3,09799 | 3,21277 | −0,11478 |
| 3 | 3,00843 | 3,15941 | −0,15098 |
| 4 | 2,94090 | 3,00113 | −0,06024 |
| 5 | 3,16510 | 3,23748 | −0,07238 |

Le gain global requis était 0,03 avec au moins quatre plis favorables, une borne corrigée positive pour chaque regroupement et des gains positifs en retirant chaque pli. Ici le gain est négatif dans tous les plis et après chaque retrait. La borne basse corrigée du gain principal vaut −0,13239 par vendeur et −0,13132 par marque–modèle. La sélection est refusée.

## Segments et ablations

| Population | n | S9 | Mélange complet | Gain |
|---|---:|---:|---:|---:|
| Anciens négociables sans km | 492 | 6,53854 | 6,76616 | −0,22762 |
| Négociables sans km | 634 | 6,08667 | 6,27176 | −0,18509 |
| Négociables avec km | 3 160 | 2,91929 | 3,04348 | −0,12419 |
| Récents négociables sans km | 142 | 4,52103 | 4,55879 | −0,03776 |
| Professionnels négociables | 1 435 | 3,29786 | 3,46770 | −0,16985 |
| Particuliers négociables | 2 359 | 3,54026 | 3,65305 | −0,11279 |

Parmi les négociables sans km, le complet améliore le mélange sans interactions de M de 0,05555 point, borne basse corrigée +0,00696 par vendeur et +0,01222 par marque–modèle. Le gain global sur cette ablation est +0,00756, bornes +0,00061 et +0,00120. Les gains sur les sans-km par pli valent +0,05571, −0,00604, +0,09002, +0,04860 et +0,08574. Ce contraste soutient l'utilité relative des interactions dans cette famille, sans établir une amélioration sur S9.

La médiane des résidus sur le segment prioritaire passe de −0,10741 à +0,00166 dans le mélange complet. La MAE augmente pourtant. Une médiane résiduelle proche de zéro à l'échelle du groupe ne garantit pas une bonne prédiction individuelle. Sur les négociables, les médianes des résidus par tranches de prédiction sont dans [conditional_bias.csv](conditional_bias.csv). Elles sont comparées sur des tranches définies par S9.

La perte intégrée entre 0,3 et 6 passe de 1,17766 à 1,23701, et entre 10 et 20 de 0,95093 à 0,97059. La corrélation des résidus du mélange complet avec ceux de S9 est 0,97921 chez les négociables. Une différence de prédictions ne suffit donc pas à apporter un gain utile.

## Courbes et stabilité

[Courbes par pli](curves.csv) · [Visualisation](curves.svg) · [Diagnostics](diagnostics.json).

Les effets partiels sont centrés sur un écart de prix nul, à autres variables fixées. Pour un particulier avec entretien oui, à A = −0,20 l'effet moyen du complet est −1,316 point avec km et −1,026 sans km. Les écarts-types entre plis sont 0,047 et 0,053. Pour D = −0,20, les effets sont −0,855 et −0,670, écarts-types 0,071 et 0,088. La bande du graphique représente le minimum et le maximum des plis, sans intervalle de confiance. Les trains se recouvrent. Ces effets conditionnels ne mesurent pas l'effet causal d'une modification du prix. Les extrémités des courbes peuvent être peu couvertes.

Le solveur converge sur les 15 ajustements externes, avec un écart primal-dual maximal inférieur à 0,0001. Les prix A et D sont davantage dispersés quand le km manque. La colinéarité et le nombre limité d'observations rendent les effets partiels dépendants de la régularisation choisie.

## Coût et reproductibilité

Le passage corrigé a pris 60,13 s, dont 9,61 s de pilote. Le premier passage invalide a pris 41,58 s, hors premier pilote interrompu non chronométré. Le budget de 30 minutes est respecté. Les contrôles et l'analyse sont légers.

[Résultats](results.json) · [OOF alignées](oof_aligned.npz) · [Segments](segments.csv) · [Exécution](run_info.json). Dans une copie de travail sans sorties P36, lancer `.venv-windows\\Scripts\\python.exe -B -m research.campagne_p36.run`, puis les modules `analyze`, `diagnostics` et `plot_curves` du même dossier. Le code refuse de réécrire les archives existantes hors correction explicitement contrôlée. Les plis ont déjà servi à d'autres campagnes. Les résultats restent exploratoires, sans confirmation indépendante.

Aucune donnée externe, aucun modèle préentraîné, aucun accès aux partitions 8173 et 9029. Aucun H2, aucune soumission ni écriture Git. Attendre une autorisation avant toute suite.
