# P35 · Réévaluation scientifique de la remise négociée

NHXDS · 16 décembre 2026 · Audit descriptif hors ligne, sans entraînement

## Décision

**Conserver S9 comme référence. Arrêter la recherche de poids fixes parmi les cinq sorties examinées.** Sur les 5 000 prédictions hors pli, même des poids choisis avec connaissance des réponses ne peuvent faire descendre leur mélange convexe global sous **3,08681** à l'arrondi près. La démonstration ci-dessous ne requiert aucun ajustement. S9 vaut 3,09992. Le meilleur mélange P31 déjà observé, 3,09148, est donc à moins de 0,00468 du meilleur score possible dans cette famille.

Je recommande de tester en premier une médiane conditionnelle qui partage l'information entre annonces avec et sans kilométrage, tout en laissant le prix relatif jouer un rôle différent. Le deuxième test, distinct, apprend les probabilités de franchir plusieurs niveaux de remise. [Deux protocoles et règles d'arrêt](PLAN.md). **Aucune observation ne permet de prévoir 2,70.** Ce résultat n'est ni établi comme possible, ni exclu pour une autre famille. Une MAE locale de 2,70 demanderait environ 2 000 points d'erreur absolue cumulée en moins.

## 1 · Périmètre, preuves et limites

Sources locales consultées : [relais](../HANDOVER.md), [kit officiel](../../README.md), [constantes](../../kit/data.py), CSV officiels du dossier data, [synthèse P0–P26](../transmission_astra_20261215/SYNTHESE.md), [audit P27](../campagne_p27_audit_astra/RAPPORT.md), bilans et protocoles ciblés jusqu'à P34. Les résultats anciens non recalculés sont identifiés par leur campagne. Aucune recherche en ligne. Le README renvoie à Kaggle pour les règles et le dictionnaire exhaustifs. Aucune copie complète trouvée localement. Je ne peux donc pas certifier des clauses absentes ni la signification métier de chaque champ. Les contraintes transmises et celles du dépôt ont été appliquées. Aucun accès aux solutions des concurrents.

**Dictionnaire opérationnel vérifié.** Une ligne représente une annonce de véhicule vendu. La cible est le pourcentage de remise par rapport au prix affiché. La MAE est exprimée en points de pourcentage. Le train compte 5 000 lignes, le test 3 000. Après exclusion à la lecture de la colonne de messages, les colonnes hors cible concordent. L'identifiant d'annonce sert à l'alignement. Le véhicule est décrit par marque, modèle, version, année, km, caractéristiques techniques, origine, première main, entretien et 16 équipements. L'annonce décrit prix, caractère ferme, localisation, calendrier, photos et longueurs de texte. Le vendeur est décrit par type, identifiant, activité, ancienneté et vérification. Aucun prix net indépendant, aucun historique de négociation exploité. Les interprétations de « ferme » ou d'une absence de km restent empiriques.

Les conventions P1 multiplient par 1 000 les prix sous 1 000 et divisent par 1 000 les cylindrées au-dessus de 10. Elles touchent 63 et 229 lignes train, 34 et 118 test. Les 8 000 prix normalisés sont multiples de 500. La médiane passe de 109 750 MAD train à 112 000 test. Cette cohérence ne garantit pas que chaque correction individuelle soit exacte.

Le score public 3,01505 est celui de la neuvième soumission [archivée](../submission9/kaggle_result.json). Rang actuel 11e communiqué par l'équipe. L'écart de 0,08487 avec l'OOF ne fournit aucune correction applicable. Les scores adverses ne sont intervenus dans aucun calcul. Les objectifs ci-dessous se rapportent aux OOF, sans extrapolation au classement.

## 2 · Quel objet statistique prédit-on ?

**Faits.** Moyenne 5,234, médiane 1,5, maximum 39,4. Les 5 000 remises sont au dixième. On observe 1 787 zéros, 542 valeurs à 0,3, aucune entre les deux et 2 671 au-dessus. Deux masses très concentrées et une partie étalée et asymétrique. Le niveau maximal observé ne définit pas une limite officielle. P29 a testé une hypothèse de censure sans succès prédictif concluant.

**Interprétation possible.** La valeur d'usage du véhicule, le prix affiché relativement aux offres comparables et la propension du vendeur à concéder peuvent se combiner. Écrire P pour le prix affiché et V = P(1−Y/100) pour le prix net reconstruit. Si V était connu, Y serait déterminé. Comme V vient de Y, il n'apporte aucune seconde observation. Une variation de prix peut aussi bien refléter un état non mesuré, un équipement ou une marge de négociation. Ni l'effet causal d'une hausse du prix, ni une valeur intrinsèque, ni un mécanisme de refus ne sont identifiables ici.

**Décision MAE.** Pour F la fonction de répartition conditionnelle, toute valeur m telle que F(m−) ≤ 1/2 ≤ F(m) minimise E(|Y−m| | X). Si L = P(Y ≤ 0,3 | X) dépasse 1/2, la médiane peut être petite même lorsque les fortes concessions sont très coûteuses. Sinon le quantile pertinent de la queue au-dessus de 0,3 est (0,5−L)/(1−L). À L = 0,40 il vaut 1/6. L'erreur d'une tête de probabilité se propage donc au choix du quantile. Une moyenne de deux médianes ne possède pas cette garantie. Une transformation monotone conserve la médiane en population, mais change le poids des erreurs lors de l'ajustement contraint.

**Implication.** Le résidu r = Y − S9 vaut en moyenne +0,991, sa médiane vaut 0. Chez les négociables, moyenne +0,696 et médiane −0,015. Une hausse globale pour corriger la moyenne serait injustifiée. Une forte erreur peut être inévitable pour une décision médiane si aucun champ disponible ne distingue les acheteurs qui obtiendront une forte remise.

## 3 · Où se perdent les points ?

Les parts divisent la somme des erreurs absolues du groupe par celle de l'ensemble. Ancien signifie année ≤ 2011, convention historique. Les huit premières lignes et les deux lignes fermes forment une partition. Le JSON propose les 16 cellules complètes, les effectifs et les deux sens d'erreur.

| Groupe | n | MAE | Part de perte | Moyenne r | Médiane r |
|---|---:|---:|---:|---:|---:|
| Particulier négociable récent, km connus | 1 364 | 2,565 | 22,57 % | +0,432 | −0,012 |
| Particulier négociable ancien, km connus | 585 | 4,168 | 15,7 % | +0,106 | −0,165 |
| Particulier négociable ancien, km absents | 324 | 6,206 | 13,0 % | +0,868 | +0,181 |
| Professionnel négociable récent, km connus | 846 | 2,183 | 11,9 % | +1,014 | −0,008 |
| Professionnel négociable ancien, km connus | 365 | 3,948 | 9,3 % | +0,848 | 0 |
| Professionnel négociable ancien, km absents | 168 | 7,180 | 7,8 % | +2,493 | −0,180 |
| Particulier négociable récent, km absents | 86 | 4,698 | 2,6 % | +0,510 | −0,369 |
| Professionnel négociable récent, km absents | 56 | 4,249 | 1,5 % | +1,389 | −0,136 |
| Particulier ferme | 598 | 3,381 | 13,05 % | +3,221 | 0 |
| Professionnel ferme | 608 | 0,648 | 2,54 % | +0,641 | 0 |

Les négociables à km connus portent **59,52 %** de la perte. Les 492 anciens négociables sans km concentrent 20,76 % pour 9,84 % de l'effectif. Leur médiane résiduelle vaut −0,107 malgré +1,423 en moyenne. Se spécialiser uniquement sur ces annonces ferait perdre l'essentiel de la couverture. Les prix fermes ont 84,16 % de zéros observés. Leur règle est informative, avec de vraies exceptions.

### Ressources nécessaires si un seul segment progresse

Pour une cible locale g et un groupe de taille n, gain requis dans le groupe = 5 000 × (3,09991967 − g) / n, tout le reste inchangé. Les lignes se recouvrent. Un gain supérieur à la MAE du groupe est impossible.

| Population | n | MAE actuelle | vers 3,00 | vers 2,90 | vers 2,80 | vers 2,70 |
|---|---:|---:|---:|---:|---:|---:|
| Ensemble | 5 000 | 3,100 | 0,100 | 0,200 | 0,300 | 0,400 |
| Négociables | 3 794 | 3,449 | 0,132 | 0,263 | 0,395 | 0,527 |
| Négociables km connus | 3 160 | 2,919 | 0,158 | 0,316 | 0,475 | 0,633 |
| Négociables km absents | 634 | 6,087 | 0,788 | 1,577 | 2,365 | 3,154 |
| Anciens négociables | 1 442 | 4,921 | 0,346 | 0,693 | 1,040 | 1,387 |
| Anciens négociables sans km | 492 | 6,539 | 1,015 | 2,032 | 3,048 | 4,064 |
| Prix fermes | 1 206 | 2,003 | 0,414 | 0,829 | 1,243 | 1,658 |
| S9 ≥ 15 | 192 | 6,105 | 2,602 | 5,206 | impossible | impossible |

### Pourquoi les grandes remises sont-elles sous-estimées ?

Les 517 cibles ≥ 15 portent 34,59 % de la perte, MAE 10,370 et sous-estimation dans 96,3 % des cas. Ce groupe est défini après observation. À l'inverse, parmi les 192 prédictions ≥ 15, 68,8 % atteignent effectivement 15. Les prédictions [1,3[ ont un résidu moyen de +1,510 et médian de −0,634. Les prédictions [8,12[ ont une médiane résiduelle de +0,673, celles de [12,16[ de −0,045. Le sens du biais varie. Les médianes conditionnelles sont moins dispersées que les réalisations dans ces données. On ne peut attribuer tout l'écart à une mauvaise calibration.

Une décomposition sans double compte découle de |y−p| = ∫ |1(y>t)−1(p>t)| dt. Chaque annonce paie la longueur des intervalles qu'elle traverse à tort. Par exemple, une prédiction de 8 pour 17 paie 2 entre 6 et 10, 5 entre 10 et 15, puis 2 entre 15 et 20.

| Intervalle de seuils | Sous-estimation | Surestimation | Contribution MAE |
|---|---:|---:|---:|
| 0 à 0,3 | 0,01674 | 0,03491 | 0,05165 |
| 0,3 à 3 | 0,21285 | 0,35943 | 0,57228 |
| 3 à 6 | 0,32884 | 0,27654 | 0,60538 |
| 6 à 10 | 0,45531 | 0,22528 | 0,68059 |
| 10 à 15 | 0,49417 | 0,12562 | 0,61980 |
| 15 à 20 | 0,30158 | 0,02955 | 0,33113 |
| 20 à 40 | 0,23619 | 0,00289 | 0,23909 |

**Lecture.** 1,906 point se joue entre 3 et 15. Réparer parfaitement les seules décisions entre 0 et 0,3 économiserait au plus 0,05165. En revanche, bien estimer la probabilité d'une petite remise peut modifier la décision bien au-delà de 0,3. Au seuil strict de 15, 511 cibles le dépassent, 132 sont correctement détectées, 379 sont manquées et 60 fausses alertes subsistent. Sur ces 379 omissions, 321 sont communes aux cinq modèles étudiés. Au seuil 10, le chiffre est 443 sur 570. Comparer strictement > et ≥ explique les effectifs différents.

## 4 · Limite démontrée des ensembles

Archives alignées de [P22](../campagne_p22/run.py), [P31](../campagne_p31/BILAN.md) et [P32](../campagne_p32/BILAN.md), cinq plis 220319. Les corrélations sont calculées sur les négociables pour éviter l'accord mécanique sur les prix fermes.

| Sortie | MAE globale | Corrélation des résidus avec S9 | Corrélation des pertes |
|---|---:|---:|---:|
| S8 | 3,12259 | 0,994 | 0,990 |
| P22 partagé | 3,18180 | 0,950 | 0,920 |
| P29 masse séparée | 3,20100 | 0,930 | 0,893 |
| P29 tronqué | 3,19604 | 0,934 | 0,900 |
| P32 CatBoost natif, archive initiale | 3,23992 | 0,966 | 0,944 |
| S9 fixe | 3,09992 | 1 | 1 |
| P31, 75 % S9 et 25 % P29 masse | 3,09148 | 0,995 | 0,992 |

Les corrélations utilisent toutes Y. Elles ne mesurent pas directement l'indépendance des informations. Un calcul plus discriminant est possible.

**Preuve.** Soit h la sortie P31 déjà publiée, sᵢ = signe(yᵢ−hᵢ), avec zéro aux égalités. Pour une prédiction x, |yᵢ−xᵢ| ≥ sᵢ(yᵢ−xᵢ). La partie droite est affine en x. Pour x = Σ wⱼ pⱼ, wⱼ ≥ 0 et Σ wⱼ = 1, la réduction de perte par rapport à S9 est donc au plus

    max_j moyenne_i [ |yᵢ − S9ᵢ| − sᵢ (yᵢ − pᵢⱼ) ].

Aucun coefficient appris. L'inégalité reste vraie si h est choisi après inspection. Les cinq termes dans l'ordre du tableau valent +0,01311, +0,00208, +0,00268, +0,00328 et −0,05471. **Le maximum borne le gain de tous les poids globaux**, y compris ceux jamais essayés. Si les poids changent par cellule prédéfinie, sommer les maxima des contributions par cellule donne encore une borne.

| Liberté des poids | Plafond du gain sur S9 | Plancher MAE OOF |
|---|---:|---:|
| Globaux | 0,01311 | 3,08681 |
| Type vendeur × prix ferme | 0,02511 | 3,07481 |
| En ajoutant ancien/récent et km manquant | 0,05592 | 3,04400 |
| En ajoutant trois tranches de L de P22 (0,35 et 0,65) | 0,09424 | 3,00568 |

Les plafonds sont arrondis, parfois lâches. Même la dernière famille ne peut atteindre 3,00 sur ces lignes. Cela ne borne ni une fonction continue de X, ni un nouvel apprentissage, ni la MAE future. Pour comparaison, en autorisant un oracle à choisir séparément par ligne la projection de Y entre la plus petite et la plus grande prédiction, la MAE descend à 2,53508 pour S8/P22 et 2,23835 pour les cinq. Dans ce dernier cas il reste 1,59483 de perte au-dessus des cinq et 0,64352 en dessous. Ces chiffres utilisent Y et ne constituent en aucun cas une performance accessible. On ne connaît pas l'erreur irréductible.

## 5 · Audit des variables économiques et du signal résiduel

### Trois sources de prix qui ne sont pas trois observations indépendantes

[S5](../campagne_01/decote.py) combine un écart au log-prix affiché LightGBM et un écart au log-prix net Ridge. HGB quantile 0,5 sur les négociables puis correction des résidus internes. [S8](../submission8/prepare.py) conserve 25 % S5 historique et 25 % diversifié, avec 50 % d'une branche qui sépare A = log P − prédiction Ridge de log P et B = prédiction Ridge de −log(1−Y/100). Le design Ridge commun implique G_net ≈ A+B par linéarité. Écart maximal mesuré 1,41 × 10⁻⁵. La séparation change la représentation disponible pour l'arbre.

Les [diagnostics Ridge archivés](../campagne_p20/analyze_p20a.py) utilisent **170319**, distinct de 220319. Calculs suivants sur les négociables, associés uniquement aux prédictions P20-A de ce découpage. L'erreur log nette compare à log V reconstruit. La corrélation mesure le lien avec −log(1−Y/100).

| Groupe | n | MAE log affiché | MAE log net | Corr. A | Corr. B |
|---|---:|---:|---:|---:|---:|
| Ensemble | 3 794 | 0,167 | 0,155 | 0,303 | 0,384 |
| km connus | 3 160 | 0,149 | 0,136 | 0,383 | 0,313 |
| km absents | 634 | 0,253 | 0,250 | 0,200 | 0,272 |
| Anciens | 1 442 | 0,236 | 0,217 | 0,345 | 0,263 |
| Récents | 2 352 | 0,124 | 0,117 | 0,282 | 0,259 |

L'erreur log nette de 0,155 est grande devant une remise médiane transformée de 0,043. B est négatif sur 3,43 % des négociables. Une référence bruitée peut rester informative. Son inversion directe amplifie le bruit, conformément au score de 10,42587 de P2. Sur 170319, MAE négociable 3,554 pour la branche A/B contre 3,582 pour G. La différence ne prouve pas une amélioration indépendante du mélange. Les auxiliaires de prix LightGBM ne sont pas mesurés par ce tableau.

### Ce qui change quand le kilométrage manque

P20-A, prix relatif A mesuré hors pli. Comparaison de A < −0,20 à |A| ≤ 0,20. A = −0,20 correspond à un prix environ 18 % sous la référence géométrique Ridge. Pour chaque strate, différence premier groupe moins second, pondérée par le plus petit effectif. Au moins trois annonces de chaque côté.

| Strates | km | Lignes couvertes | Écart P(Y ≤ 0,3) | Écart P(Y ≥ 15) | Écart moyen de signe du résidu A/B |
|---|---|---:|---:|---:|---:|
| Vendeur type, ancien, entretien | connus | 2 777 | +33,30 pts | −3,61 pts | −0,102 |
| Idem | absents | 460 | +7,07 pts | +7,08 pts | +0,066 |
| Vendeur type, année exacte | connus | 2 745 | +33,34 pts | −5,56 pts | −0,097 |
| Idem | absents | 414 | +8,26 pts | +1,34 pt | −0,012 |

Le contraste des petites remises persiste. L'inversion pour les fortes remises est fragile. Les populations changent avec les strates. La référence elle-même utilise M, l'âge et l'entretien. Un état inobservé ou une précision différente du prix pourraient suffire à expliquer les écarts. Les données ne démontrent ni une sélection sur le vrai km, ni un effet causal du manque. D'où le témoin sans interaction M de H1.

### La probabilité de petite concession et l'entretien

[P22](../campagne_p22/run.py) estime p₀ puis pₘ conditionnellement aux positifs, et neuf quantiles sur Y > 0,3. L = p₀ + (1−p₀)pₘ. Chez les négociables, L moyen 33,48 % pour 34,37 % observés, Brier 0,150. Pour les 853 annonces avec L entre 35 et 65 %, Brier 0,240 et médiane résiduelle S9 −0,204. Les 2 310 sous 35 % portent à elles seules 61,33 % de la perte globale. Une bonne moyenne de probabilité ne garantit pas une bonne décision individuelle.

Dans ce dernier groupe, 462 « non » en entretien ont une médiane résiduelle +0,790 et 58,4 % de sous-estimations. Les 1 010 « oui » ont −0,077 et 49,0 %. Pour « non », la moyenne de signe est positive dans chaque pli (+0,16, +0,11, +0,09, +0,06, +0,42). Après comparaison dans 29 strates communes de type, cohorte, M, S9 et L, l'écart de signe non moins oui vaut +0,141 sur 1 344 lignes. Les tranches exactes figurent dans le script. P22 et S9 incorporent déjà l'entretien. Ce signal conditionnel exploratoire pourrait refléter des erreurs partagées.

**Contrôle de taille d'effet.** Une translation libre de la prédiction par groupe, sans écrêtage, ne peut gagner davantage que la baisse de somme des écarts absolus au centre médian du groupe. Sur résidus triés, cette somme minimale égale somme de la moitié haute moins somme de la moitié basse. Sans ajuster de modèle, plafond rétrospectif global de 0,00194 par entretien, 0,00501 par tranche de L, 0,01034 pour les neuf croisements, prix fermes inchangés. Ces associations seules ne suffisent pas. Elles motivent des formes de courbes différentes.

## 6 · Validation, dépendances et reproductibilité

**Recouvrement.** Les indices des cinq plis mélangés 220319 ont été reconstruits et comparés aux OOF. La fréquence de présence dans l'apprentissage correspondant est mesurée pour une annonce de validation puis pour une annonce test face au train entier.

| Clé | OOF | Test |
|---|---:|---:|
| Vendeur | 40,86 % | 39,17 % |
| Vendeur parmi les professionnels | 100 % | 99,92 % |
| Vendeur parmi les particuliers | 0 % | 0 % |
| Marque-modèle | 97,76 % | 97,30 % |
| Marque-modèle-année | 77,64 % | 81,43 % |
| Même triplet présent au moins cinq fois | 14,84 % | 22,17 % |
| Version parmi les versions renseignées | 17,32 % | 21,57 % |
| Marque-modèle-année-km-prix brut | 0,24 % | 0,30 % |

Aucun doublon exact sur les champs communs hors identifiant, ni dans le train ni entre train et test. Une clé technique approchée peut correspondre à plusieurs véhicules. Ces contrôles ne prouvent pas l'indépendance. Les taux version de la rubrique recouvrement du JSON incluent les absences comme modalité, la ligne du tableau utilise version_presente.

**Vendeurs.** 2 957 particuliers distincts pour 2 957 lignes. Les 2 043 lignes professionnelles se répartissent entre 129 identifiants, maximum 245. L'inverse de la somme des carrés des parts vaut 33,58 vendeurs de même poids, indicateur de concentration. Pour 128 identifiants, la ville varie. L'ancienneté et le nombre d'annonces varient pour les 129. Ce sont des attributs de ligne, à ne pas figer comme profil certain. Sur les paires de professionnels négociables du même pli, corrélation résiduelle de 0,006 pour 6 021 paires de même vendeur contre −0,001 entre vendeurs. À type, cohorte et disponibilité km identiques, 1 835 paires marque-modèle donnent 0,045 contre 0,001 pour même marque et modèle différent. La corrélation des signes est de 0,030 dans le premier groupe. Seulement 17 paires de version renseignée identique dans ces strates. Paires dépendantes, domination des groupes fréquents, orientation par ordre de fichier. Aucun effet vendeur résiduel fort n'est établi.

**Transfert.** Les km manquent sur 16,32 % puis 15,40 %, la version sur 33,36 % puis 34,93 %. Distance de variation totale des villes 0,0292, de l'année 0,0312, du statut ferme 0,0041. Plus grand écart moyen standardisé absolu parmi les colonnes numériques brutes 0,062 pour Bluetooth. Ces marges n'excluent pas des interactions déplacées. En remplaçant seulement les poids des 16 cellules par les fréquences test, la MAE OOF passe à 3,07146, différence −0,02846. C'est une standardisation sous hypothèse de perte conditionnelle stable. Elle ne mesure ni la MAE test ni la composition du sous-ensemble public.

**Verdict.** Le KFold aléatoire reproduit assez bien le contraste entre professionnels connus et particuliers nouveaux. Grouper systématiquement par vendeur testerait une population différente. Une validation groupée pourrait servir de stress test. Les 4 000 lignes externes donnent moins de comparables que les 5 000 finales. Sans année de publication complète ni connaissance du tirage public, aucune équivalence temporelle ou conditionnelle n'est prouvée.

**Fuites et asymétries.** Inspection de [validation](../campagne_01/validation.py), [prix](../../kit/research_four_hypotheses.py), [variables relatives](../../kit/research_features.py), [correcteur](../../kit/research_missingness_local_20261213.py), [S8](../submission8/prepare.py), [P22](../campagne_p22/run.py) et [S9](../submission9/prepare.py). Les chemins examinés excluent id, cible et messages des variables brutes. La présence d'une autre expérience historique sur les messages dans un module partagé ne signifie pas qu'elle est appelée. L'écart net utilise Y du sous-apprentissage uniquement. Les requêtes externes sont masquées. Le correcteur S8 reconstruit les auxiliaires dans trois sous-plis. Les niveaux catégoriels sont tirés de l'apprentissage. Le prix de référence exclut la ligne dans son groupe si possible, le repli global inclut son propre prix connu. Aucun usage direct de la cible externe trouvé. Cette inspection statique ne garantit pas tous les états d'exécution passés.

Les variables auxiliaires des lignes d'apprentissage utilisent une prédiction hors pli, celles des requêtes une moyenne de cinq. La dispersion change. Le correcteur est construit sur des sous-trains négociables plus petits, le principal utilise des auxiliaires issus du train complet du pli. Un modèle empilé entraîné naïvement sur des OOF globales pourrait réintroduire les cibles du pli externe via les autres plis. Toute nouvelle estimation qui consomme ces sorties doit les régénérer à l'intérieur du train correspondant.

**Incertitude.** MAE S9 par pli 3,287, 3,098, 3,008, 2,941 et 3,165. Le gain S9 sur S8 de 0,02267 est positif cinq fois. L'erreur type descriptive par sommes de gains centrés vaut 0,00736 par ligne, 0,00764 par vendeur, 0,00775 par marque-modèle et 0,00973 par pli. Pour le gain P31 de 0,00844, ces quatre valeurs sont 0,00702, 0,00709, 0,00753 et 0,00863. Cinq plis ne sont pas cinq réplications indépendantes. Les apprentissages se chevauchent, les modèles sont figés, les grappes se croisent. Les intervalles historiques et corrections par campagne ne couvrent pas le choix adaptatif depuis P0, particulièrement sur 220319 depuis P22. Une autre graine sur les mêmes lignes ne donne pas un échantillon neuf.

**Parité.** La [recette envoyée](../submission9/manifest.json) est 50 % S8, 25 % P22 et 25 % P25-bis. L'alpha final 1,5 reproduit S8 à 3,56 × 10⁻¹⁵ près. Reconstruction du CSV S9 par 75/25 à moins de 5 × 10⁻¹⁵. L'OOF P26 adaptative 3,09403 a choisi 15, 5, 0,5, 1,5 et 1,5 selon le pli. Elle évalue une procédure différente du mélange fixe. Le [contrôle P28](../campagne_p28/PROTOCOLE.md) signale l'absence d'estimateur S9 sérialisé. Les sorties se reproduisent par combinaison. L'identité de tout futur réentraînement reste à vérifier. Archiver à l'avenir transformations, versions, graines, états des modèles, prédictions intermédiaires, puis tester le rechargement sur des lignes témoins.

## 7 · Ce que l'historique permet d'écarter

| Campagnes consultées | Résultat historique et conséquence |
|---|---|
| P0–P3 | L'imbrication, les unités et l'auxiliaire net aboutissent à 3,20607 en confirmation P3. Conserver la discipline des sous-plis. |
| P4–P7 | Km latents, texte générique, résidus, volatilité vendeur, densité locale et géographie sans gain stable. P5 localise les fortes erreurs. Faible couverture des voisins exacts confirmée ici. |
| P8–P12 | QRF et ratio semi-paramétrique décevants. P9 conserve λ = 1. La factorisation rang 2 P10 aide surtout au mélange P12 à 3,15903. P11 ne valide pas l'inférence bayésienne des km. |
| P13–P16 | Co-apprentissage latent fragile, régimes P14 en perte, abstention P15 sans couverture, P16 descriptif. Pas de nouvel espace latent libre justifié sur 5 000 lignes. |
| P17–P19 | Retirer l'entretien dégrade les auxiliaires. Paires Ridge et correction de niveau de prix avec km absents non concluantes. Tester la réponse à la position de prix. |
| P20 A–D, P21 | A/B et diversification alimentent S8. Supprimer le correcteur coûte 0,03744. Noyau quantile à 3,49269 contre P12 à 3,19155 sur les mêmes plis. |
| P22–P26 | P22 apporte des erreurs différentes. Valorisation hiérarchique P23, boosting L1 P24 et réglages P25/bis sans preuve robuste. P26 adaptatif diffère du modèle envoyé. |
| [P27](../campagne_p27_audit_astra/RAPPORT.md), [P28](../campagne_p28/BILAN.md) | Diagnostic des masses et de la queue. Correction probabiliste arrêtée après un pli, 3,27427 contre 3,28718. Hypothèse ouverte, coût élevé. |
| [P29](../campagne_p29/BILAN.md) à [P32](../campagne_p32/BILAN.md) | Censure 3,11471, inverse P30 3,18609, mélange ordinal direct 3,21406. P31 gain faible, P32 meilleur mélange 3,11705. Les données ne justifient pas de répéter ces spécifications. |
| [P33](../campagne_p33/BILAN.md) et [P34](../campagne_p34/PROTOCOLE.md) | P33 montre la rareté du texte et des conflits techniques. P34 teste déjà l'extraction et les statuts de cohérence. Cette question reste séparée de H1 et H2. |

Scores provenant de partitions différentes, comparables seulement à leurs témoins appariés. Les méthodes locales, hiérarchiques et les représentations apprises sur les seules données officielles ont une motivation théorique. La rareté des versions, la faiblesse des corrélations résiduelles par vendeur et l'historique des factorisations favorisent ici une petite représentation à effets partagés. Un spécialiste isolé perdrait trop de lignes. L'absence de progrès d'une variante ne réfute pas sa famille entière.

### Contrôle complémentaire P34 sur cinq plis

Les fichiers de P34 sont apparus au cours de cet audit. P35 a seulement lu les cinq blocs produits séparément. Identifiants via indices et ordre du train, parité S9 exacte et identité de chaque variante S9 + 0,375 × (branche modifiée − branche témoin) vérifiées. La modification ne touche que la branche A de S8.

| Variante P34 | MAE OOF | Gain sur S9 | Plis gagnés |
|---|---:|---:|---:|
| Extraction technique | 3,09410 | 0,00582 | 3/5 |
| Cohérence | 3,09706 | 0,00286 | 3/5 |
| Extraction et cohérence | 3,09522 | 0,00470 | 3/5 |
| Avec choix interne de l'auxiliaire enrichi | 3,09913 | 0,00079 | 3/5 |
| Moitié S9 et moitié variante conjointe | 3,09632 | 0,00360 | 3/5 |

Le gain de la variante conjointe passe de 0,03347 sur le premier pli à 0,00470 sur les cinq. Aucune variante n'atteint les deux conditions de gain et de régularité. En élargissant les cinq sorties du §4 aux cinq variantes finales P34, le même calcul d'appui P31 donne un plafond de gain global de **0,01867** environ. Cette borne ne porte pas sur les branches A isolées.

**Deuxième mesure de l'interaction prix et km.** Les écarts D au log(1+prix) LightGBM archivés par P34 permettent de refaire la comparaison du §5 sur 220319. Pour D < −0,20 contre |D| ≤ 0,20 à année exacte et type vendeur communs, la différence de fréquence de Y ≤ 0,3 vaut +26,90 points avec km (2 664 lignes couvertes) et +11,55 sans km (394 lignes). Pour Y ≥ 15, elle vaut −5,55 et +0,65 points. Le contraste est donc également visible avec un autre estimateur. Les annonces sont les mêmes, ce qui exclut d'y voir une confirmation indépendante. L'erreur absolue moyenne de D chez les négociables vaut 0,171 avec km et 0,274 sans km. L'enrichissement technique donne 0,171 et 0,277. Le léger gain moyen sur le prix toutes lignes confondues, de 0,18922 à 0,18904, ne résout pas l'incertitude sur les annonces sans km.

## 8 · Reproduction

Depuis la racine, avec Python 3.12.13, pandas 3.1.1 et NumPy 2.5.4, exécuter uniquement

```powershell
.\.venv-windows\Scripts\python.exe -B research/campagne_p35_audit_fondamental_astra/audit.py
```

Le [script](audit.py) lit les CSV et les NPZ explicitement nommés, contrôle les empreintes et les alignements, puis écrit seulement [DIAGNOSTIC.json](DIAGNOSTIC.json). Le JSON conserve les empreintes des entrées, proportions entre 0 et 1, unités de MAE en points et erreurs de prix en logarithmes naturels. Les entrées « signes » sont des moyennes de signe avec égalités à zéro. Les statistiques par Y sont rétrospectives. Les seuils descriptifs ont été examinés sur ces données. Les résultats ne sont pas confirmatoires. Aucune partition réservée n'a été calculée ou lue.
