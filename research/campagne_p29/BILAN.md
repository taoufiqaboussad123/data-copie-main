# P29 · seuil de concession et censure

## Décision

**Conserver S9.** La variante censurée mélangée obtient **3,11471**, contre **3,09992** pour S9. La variante à masse séparée atteint 3,09463, un gain exploratoire de seulement 0,00529. Aucune configuration ne satisfait le seuil de 0,03 avec les trois critères. S9 reste la référence publique à 3,01505.

[Préenregistrement](PROTOCOLE.md) · [Diagnostic](diagnostic.json) · [Populations](populations.csv) · [Résultats complets](results.json) · [Segments](segments.csv) · [Audit](audit.json) · [Archive P28](ARCHIVE_P28.md).

## Diagnostic sans entraînement

Sur 5 000 annonces, 1 787 ont une remise nulle (35,74 %), 542 valent exactement 0,3 % (10,84 %) et aucune ne se situe strictement entre 0 et 0,3 %. Les 5 000 valeurs sont sur une grille de dixièmes. Les 0,4 et 0,5 apparaissent respectivement 17 et 15 fois. Parmi les 2 671 valeurs supérieures à 0,3, 276 sont entières, 559 sont des multiples de 0,5 et 46 des multiples de 5. Ces comptages ne démontrent pas un arrondi à l’unité ou à 5.

La fréquence de 0,3 parmi les remises positives vaut 20,88 % chez les professionnels et 15,40 % chez les particuliers. Elle atteint 27,18 % à Casablanca et 7,60 % à Marrakech. Elle vaut 5,24 % sur les prix fermes et 17,60 % sur les négociables. Les différences sont descriptives et peuvent refléter la composition des populations. Les tests de contingence sont exploratoires, sans correction de multiplicité ni contrôle de dépendance entre annonces.

La concentration à 0,3 est compatible avec un plancher d’observation, une concession symbolique distincte, ou un mécanisme d’arrondi combiné à l’hétérogénéité. La grille seule ne permet pas d’identifier un seuil latent. Ces observations motivent une comparaison prédictive, sans établir la censure.

## Méthode

Les cinq plis 220319 et les sorties S8/P22 archivées sont communs à toutes les variantes. Les empreintes des cinq blocs P22, des 20 éléments du manifeste P28 et des 12 fichiers du manifeste S9 concordent. Les variables A, B et de marché sont reconstruites dans chaque apprentissage externe, avec les sous-plis historiques. Les transformations et paramètres de H2 sont ajustés sur le train uniquement. Le pilote technique 80/20, interne au premier train externe, a contrôlé le gradient, la convergence et le coût. Aucun choix de paramètres n’a suivi ses scores.

H2 utilise une distribution positive de la forme F(z) = sigmoid((h(z) − η)/exp(s)). La fonction h croît par morceaux et ses deux ancrages fixent sa position et son échelle. η dépend des caractéristiques économiques et des catégories, s de l’année, de l’absence de km et du statut ferme. Les pénalités et les nœuds sont fixés avant calcul.

- **C** attribue à 0,3 la probabilité F(0,35). Les valeurs suivantes utilisent la probabilité de leur intervalle d’arrondi.
- **C séparé** conserve la queue de C, mais remplace la masse à 0,3 par la probabilité conditionnelle de P22.
- **T** ajuste la même famille à la queue seule, conditionnée à dépasser 0,35, et utilise également la masse P22.

Les trois modèles utilisent le même p₀ de P22. La médiane de la distribution complète est inversée à 0,5 et arrondie au dixième. Chaque mélange conserve 75 % S8 et 25 % du modèle étudié. C contre C séparé isole l’usage de la masse liée à la loi. C séparé contre T compare la queue avec la même règle de masse. P22 garde ses neuf quantiles libres et son montant interpolé historique.

## Résultats OOF

| Modèle seul | MAE |
|---|---:|
| P22 partagé | 3,18180 |
| C | 3,29054 |
| C séparé | 3,20100 |
| T | 3,19604 |

| Mélange avec 75 % S8 | MAE | Gain sur S9 | Plis favorables |
|---|---:|---:|---:|
| S9 | 3,09992 | — | — |
| C | 3,11471 | −0,01479 | 1/5 |
| C séparé | 3,09463 | +0,00529 | 4/5 |
| T | 3,09516 | +0,00476 | 4/5 |

| Contraste, gain positif favorable au premier | Gain | IC simultané descriptif |
|---|---:|---:|
| C mélange / S9 | −0,01479 | [−0,03511 ; +0,00098] |
| C mélange / T mélange | −0,01955 | [−0,02705 ; −0,01460] |
| C mélange / C séparé mélange | −0,02008 | [−0,03013 ; −0,01451] |
| C séparé mélange / T mélange | +0,00053 | [−0,00117 ; +0,00276] |
| T mélange / S9 | +0,00476 | [−0,00809 ; +0,01557] |

Les intervalles utilisent 10 000 rééchantillonnages appariés des cinq blocs de plis et une correction Bonferroni sur les cinq contrastes. Ils sont fragiles avec cinq blocs et des apprentissages chevauchants. Ils décrivent la stabilité sur ces plis déjà exploités, sans confirmation indépendante. Le gain du mélange C par pli vaut −0,00452, −0,02191, −0,04391, −0,00824 et +0,00464.

## Calibration et segments

Pour la probabilité conditionnelle de 0,3 parmi les 3 213 remises positives, le Brier de C vaut 0,11150 contre 0,09902 pour P22. C prédit 16,61 % en moyenne pour 16,87 % observés. Une moyenne bien calibrée peut cacher des erreurs individuelles. La couverture du quantile médian de la queue vaut 50,17 % pour C et 50,09 % pour T. Les NLL moyennes de queue par pli sont presque identiques, 5,17971 et 5,17969.

Le mélange C perd 0,01932 sur les 3 794 négociables et 0,02040 sur les 492 anciens négociables sans km. C séparé gagne respectivement 0,00634 et 0,01101. Les gains sur les 816 annonces sans km valent −0,00482 pour C et +0,02056 pour C séparé. Les segments se recouvrent et restent exploratoires. Les résultats détaillés par vendeur, photos, statut et âge figurent dans le CSV.

## Coût et reproductibilité

Le pilote a pris 7,52 s. L’estimation avec marge était de 109,66 s au total. Les cinq plis ont pris 48,84 s, soit 56,35 s avec le pilote, hors démarrage et analyses descriptives. La limite était de 2 100 s. Les dix optimisations ont terminé sur le critère de réduction relative de l’objectif. Le gradient final maximal est 0,000375, les contrôles numériques initiaux restent sous 8 × 10⁻¹¹ et aucune pente n’atteint sa borne.

[Diagnostic](diagnostic.py) · [Modèle](model.py) · [Pilote](pilot.py) · [Exécution](run.py) · [Analyse](analyze.py) · [Audit](audit.py) · [Temps et empreintes](run_info.json). Les fichiers `fold_*.npz` et `fold_*.json` conservent les prédictions, paramètres et transformations. Pour reproduire, utiliser `.venv-windows/Scripts/python.exe` dans une copie de travail sans les sorties P29, puis lancer `diagnostic.py`, `pilot.py`, `run.py`, `analyze.py` et `audit.py` dans cet ordre. Les scripts d’entraînement refusent d’écraser les résultats existants.

La censure proposée n’apporte pas de gain prédictif démontré. Ce résultat ne prouve pas que le mécanisme réel est absent. P28 reste suspendue et H1 ouverte. Les partitions 8173 et 9029 restent réservées. Aucun envoi, aucune opération Git et aucun lancement de P30.
