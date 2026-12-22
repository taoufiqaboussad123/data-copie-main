# P89 — Processus générateur de `discount`

## Ce qui est observé directement

Les 5 000 cibles prennent 308 valeurs, de 0 à 39,4, et sont toutes sur la grille décimale de 0,1. Le compte exact est : 1 787 zéros (35,74 %), 542 valeurs de 0,3 (10,84 %), aucune valeur strictement entre 0 et 0,3, et 2 671 valeurs au-dessus (53,42 %). La médiane est 1,5 et la moyenne 5,234. Après 0,3, la plus petite différence entre valeurs distinctes est également 0,1.

Ces faits établissent une quantification de la variable enregistrée. Ils ne disent pas si la remise a été saisie au dixième, arrondie après calcul, ou produite sur une grille latente. Le saut 0 → 0,3 peut refléter une règle métier, une censure, un arrondi ou une convention de saisie; le CSV seul ne permet pas de les départager.

## Associations conditionnelles descriptives

| Groupe observable | n | Moyenne | Médiane | P(Y=0) | P(Y=0,3) |
|---|---:|---:|---:|---:|---:|
| Prix négociable | 3 794 | 6,259 | 4,2 | 20,35 % | 14,02 % |
| Prix ferme | 1 206 | 2,010 | 0 | 84,16 % | 0,83 % |
| Vendeur privé | 2 957 | 6,621 | 4,8 | 20,49 % | 12,24 % |
| Concessionnaire | 2 043 | 3,227 | 0 | 57,81 % | 8,81 % |
| Km absent | 816 | 9,093 | 7,4 | 32,11 % | 4,78 % |
| Km présent | 4 184 | 4,481 | 0,8 | 36,45 % | 12,02 % |

Par tranche de prix, la moyenne descend de 7,39 au quartile inférieur à 3,99 au quartile supérieur, mais les médianes sont 4,1; 0,8; 1,55; 1,1. L'asymétrie et les masses ponctuelles rendent une règle monotone simple inadéquate. Les remises moyennes augmentent avec les tranches d'âge suffisamment peuplées : 3,01 (5–10 ans), 4,02 (10–15), 6,77 (15–20), 9,69 (20–30); ces différences descriptives peuvent refléter composition, état, prix et vendeurs, pas un effet causal de l'âge. Les tableaux complets sont `dgp_by_*.csv`.

Les valeurs au-dessus de 0,3 montrent des concentrations locales, par exemple 6,0 (34 annonces), 3,2 (28), 7,5 (28), mais les fréquences les plus élevées sont faibles au regard de 2 671 observations. P86 rapporte que les sommets d'histogrammes changent avec l'origine et la largeur des classes. Cela ne constitue pas une preuve de populations latentes distinctes.

## Hypothèses confrontées aux preuves

| Hypothèse | Éléments compatibles | Éléments manquants / conclusion |
|---|---|---|
| Arrondi ou saisie au dixième | Les 5 000 valeurs sont sur la grille de 0,1 | Impossible de distinguer saisie et arrondi sans cible source plus précise; ce fait seul ne crée pas un prédicteur |
| Règle structurelle pour 0 et 0,3 | Atomes importants, aucune valeur dans l'intervalle | Les modèles de masses conditionnelles P14/P22/P29/P69 n'ont pas donné de gain robuste; aucun seuil métier explicite observé |
| Grille de remise en dirhams liée au prix | Mathématiquement possible si Y dérive d'un montant arrondi | P84 n'a pas trouvé de concentration monétaire conditionnelle robuste; aucune contrainte en MAD ne sera imposée |
| Négociation à plusieurs régimes latents | Asymétrie, atomes et pics descriptifs | P14 et P86-bis ont perdu; les pics varient avec les bins; aucun marqueur de régime au test identifié |
| Remise expliquée par âge/prix/km | Associations conditionnelles claires dans les tableaux | Associations marginales confondues et déjà largement travaillées; la formule symbolique ci-dessous perd contre T4 |

Aucune preuve locale ne permet d'affirmer que les données sont synthétiques. Le meilleur résumé reste une cible quantifiée et fortement asymétrique, avec une masse ferme/négociable importante et une queue dont les déterminants résiduels ne sont pas encore identifiés.

## Rupture train/test

Les médianes marginales de l’année et de plusieurs champs de vendeur/annonce sont proches entre train et test. Le prix médian vaut 108 000 contre 111 250 MAD; le km médian 57 000 contre 55 250, avec 16,32 % contre 15,40 % de km absents. Ce sont des contrôles marginaux, pas un test de dérive conditionnelle. Le script enregistre le détail dans `dgp_diagnostics.json`. Le test n’a pas de cibles : aucune conclusion de performance ou d’équilibre conditionnel train/test n’est possible.

## Reproductibilité

`python -B -X utf8 research/campagne_p89/discover_target.py` recalcule les comptes et tableaux depuis les CSV officiels. Les colonnes `id`, `discount` et `n_messages` ne sont pas utilisées comme prédicteurs par le diagnostic ou le modèle P89.
