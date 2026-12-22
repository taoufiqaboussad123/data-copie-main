# P79 · Concurrence locale et substituabilité · pilote H2

**Décision : conserver S11 et arrêter au pli 1.** Sur les 1 000 annonces, T2 gagne 0,00074 point contre T0 mais perd 0,00089 contre T1. Sur le support commun avec le témoin négatif, T2 devance T3 de 0,00048 au global. Les intervalles incluent zéro. Aucune preuve que la localisation des alternatives apporte un gain au-delà du positionnement général du prix. Ce seul pli ne permet pas d'exclure tout effet économique de concurrence.

[Protocole figé](PROTOCOLE.md) · [P76](../campagne_p76/complement_economique/PROTOCOLE_PROPOSE.md) · [Scores](scores.csv) · [Intervalles](comparaisons.csv) · [Villes](villes.csv) · [Amplitude des corrections](deplacements.csv)

## 1. Comparaisons appariées

Les scores sont des MAE en points de remise. Le gain contre un témoin vaut MAE du témoin moins MAE de T2. Le chiffre de 2,99084 concerne les cinq plis historiques de S11. La valeur comparable à P79 est **3,209755 sur le seul pli 1**.

| Population principale | n | T0 S11 | T1 prix | T2 prix et concurrence | Gain T2/T0 | Gain T2/T1 |
|---|---:|---:|---:|---:|---:|---:|
| Pli entier | 1 000 | 3,209755 | **3,208119** | 3,209013 | +0,000743 | −0,000894 |
| Couverture T1/T2 | 241 | 2,333600 | **2,326810** | 2,330519 | +0,003081 | −0,003709 |
| Hors couverture | 759 | 3,487955 | 3,487955 | 3,487955 | 0 | 0 |

241 annonces sur 753 négociables ont au moins cinq alternatives locales issues de deux vendeurs et dix extérieures. Les autres conservent T0. Les 163 annonces sans km et les 247 prix fermes ne sont jamais modifiés. Ces groupes peuvent se recouper. La MAE plus faible du sous-groupe couvert existe déjà pour T0.

### Comparaison équitable avec T3

Le tirage de m annonces hors ville doit laisser au moins dix offres de comparaison disjointes. Cette contrainte retire 14 annonces externes. Les correcteurs T1 et T2 ont été réestimés sur les mêmes 735 lignes internes que T3 avant de mesurer cette comparaison. Le reste du pli conserve S11 dans chaque bras.

| Support commun | n | T0 | T1 | T2 | T3 extérieur | Gain T2/T3 |
|---|---:|---:|---:|---:|---:|---:|
| Pli entier après repli | 1 000 | 3,209755 | **3,208498** | 3,208758 | 3,209239 | +0,000482 |
| Annonces couvertes | 227 | 2,304037 | **2,298499** | 2,299642 | 2,301765 | +0,002122 |

Les lignes « principal » des CSV incluent aussi T3 pour documenter sa stratégie de repli, mais **seules les lignes « commun » servent à juger T2 contre T3**. Au sein des 227 lignes, T2 améliore T3 pour 117, le dégrade pour 101 et donne une égalité pour 9. Il perd 0,001144 de MAE face à T1 sur ces mêmes annonces. La fréquence des victoires ne mesure pas leur amplitude.

### Incertitude globale

Intervalles bootstrap appariés à 95 % avec correction de Bonferroni pour trois contrastes, 5 000 tirages par méthode. Les trois lignes ci-dessous utilisent les populations prévues. Les résultats sur les seuls couverts figurent dans le CSV.

| Contraste | Gain | Vendeurs, 699 blocs | Espace, 154 blocs |
|---|---:|---:|---:|
| T2 contre T0, principal | +0,000743 | [−0,012441 à +0,013444] | [−0,012976 à +0,014556] |
| T2 contre T1, principal | −0,000894 | [−0,003247 à +0,001544] | [−0,003625 à +0,001349] |
| T2 contre T3, commun | +0,000482 | [−0,003527 à +0,004467] | [−0,003788 à +0,004637] |

Les intervalles sont conditionnels aux modèles, aux références et à l'unique tirage de T3. Ils ne mesurent pas la variabilité d'un réentraînement ou de la sélection historique du pli. Les blocs spatiaux sont ville × cellules de 0,04 degré. Le support commun égalise les observations et la taille du tirage. T3 dispose toutefois d'une référence extérieure plus petite après prélèvement. Le contraste avec T1 isole plus directement la valeur des deux variables de concurrence.

## 2. Où se trouve le petit gain ?

| Segment principal couvert | n | MAE T0 | MAE T1 | MAE T2 | Gain T2/T0 |
|---|---:|---:|---:|---:|---:|
| Professionnels | 82 | 2,54275 | 2,51761 | 2,52887 | +0,01388 |
| Particuliers | 159 | 2,22574 | 2,22841 | 2,22823 | −0,00249 |
| 5 à 9 alternatives | 77 | 2,41740 | 2,44636 | 2,45643 | −0,03903 |
| 10 à 19 | 77 | 2,56892 | 2,58999 | 2,59489 | −0,02598 |
| 20 ou plus | 87 | 2,05116 | 1,98807 | 1,98509 | +0,06607 |

Le meilleur segment apparent, 20 alternatives ou plus, s'améliore aussi avec le tirage extérieur. Sur les 87 lignes du support commun de ce segment, T3 obtient 1,97796 contre 1,98610 pour T2. Cette observation ne justifie pas de choisir une règle après lecture des résultats.

Le gain global principal T2/T0 varie de −0,00449 à +0,00496 en retirant une ville à la fois. Sans Rabat il vaut −0,00449. Le gain T2/T1 reste négatif après chacun des dix retraits. Sur les 241 annonces, la correction T2 déplace la prédiction de +0,261 point en moyenne, avec résidu médian passant de 0 à −0,121. Les bornes de ±2 n'ont tronqué aucune déviation. La correction semble monter trop fréquemment pour cette population. Cela ne permet pas d'inférer un comportement des acheteurs ou un stock d'offres simultanément disponibles.

**Règles P76.** Ni le seuil global de +0,010 contre T0 ni celui de +0,005 contre T1 n'est atteint. Aucun contrôle ne permet d'attribuer un avantage stable à la localisation des alternatives. Pas de poursuite automatique, pas de choix de seuil ou de graine après mesure.

## 3. Validité, temps et conservation

- Seul le premier pli externe du découpage 220319 a été évalué. Dans ses 4 000 lignes d'apprentissage, trois sous-plis mélangés 790001 ont fourni une seule prédiction interne par ligne. Les ensembles d'apprentissage comptent 2 666, 2 667 et 2 667 lignes. S11 interne a été reconstruit via le chemin P53, y compris S8, P22, les estimations de valeur et la géographie. Aucune OOF des quatre autres plis externes n'a servi à ajuster les corrections.
- Les références internes proviennent du sous-apprentissage correspondant et les externes du train externe. Les alternatives sont sélectionnées sans prix ni remise, dans le respect des exclusions du protocole. Le tirage T3 est sans remplacement et disjoint de son complément. Les références comprennent les prix fermes, les requêtes modifiables les excluent. Aucune donnée de test ni aucun message n'a servi.
- Respectivement 270, 276 et 267 annonces internes sont éligibles, soit 813/4 000 (20,33 %), contre 241/1 000 (24,10 %) en externe. T3 couvre 235, 251 et 249 annonces internes, soit 735/4 000 (18,38 %), contre 227/1 000 (22,70 %). L'écart de taille des marchés de référence limite le transfert des coefficients.
- Les sorties externes S11 ont été vérifiées contre la reconstruction géographique du S9 archivé avec écart maximal nul. Le solveur utilise une continuation numérique et valide les coefficients par une borne duale de la perte absolue pénalisée originale. Écart maximal inférieur à 3,13 × 10⁻⁷ pour les cinq ajustements. Les prédictions ont été écrites avant l'évaluation. Le contrôle sans entraînement a vérifié les 26 empreintes, les positions, les reconstitutions et les MAE.
- Le processus principal a été borné à 11 processeurs logiques sur 22 avant les calculs. Les trois processus internes ont chacun hérité du même ensemble et ont utilisé les cinq premiers de ces onze. Temps mural du lot interne 274,28 s hors démarrage de l'interpréteur, sous-tâches parallèles de 250,31 à 264,41 s. Début des contrôles vers 17 h 02 min 52 s UTC, résultats vers 17 h 09 min 48 s, vérification à 17 h 10 min 43 s. Le budget de 15 min est respecté.
- P78 laissé en pause. Aucun autre pli externe ou de confirmation évalué, aucune modification de S11. Les NPZ et paramètres de correction sont conservés, pas les estimateurs intermédiaires de S11 reconstruits.

## 4. Reproduction

[Découpage et reconstructions](nested.py) · [Références et coefficients](fit.py) · [Évaluation](evaluate.py) · [Contrôle de lecture](verify.py) · [Paramètres](fit.json) · [Empreintes](manifest.json)

Depuis la racine, la commande suivante contrôle les résultats sans entraîner de modèle.

```powershell
.\.venv-windows\Scripts\python.exe -B -m research.campagne_p79.verify
```

Pour reproduire ultérieurement les calculs complets après autorisation, travailler dans une copie sans les sorties P79 et exécuter successivement les modules nested, fit et evaluate de ce dossier. Les sorties précédentes sont protégées contre l'écrasement. Les trois reconstructions ne concernent que les sous-plis internes du pli 1.
