# P27 · Ce que S9 apprend et ce qui lui échappe

**NHXDS · Audit du 15 décembre 2026 · MAE en points de remise · Aucun entraînement**

[Lecture en deux minutes](SYNTHESE.md) · [Plan expérimental détaillé](PLAN.md) · [Calculs](audit.py) · [Contrôles](controles.json)

## 1. Décision stratégique

Conserver les fichiers S9 et prendre comme témoin opérationnel **S9 fixe**, soit 75 % S8 et 25 % P22 partagé. Les archives permettent d'en calculer la MAE de développement à **3,09992**. Le **3,09403** de P26 reste valide pour la procédure adaptative évaluée. Les deux nombres répondent à des questions différentes.

Le signal le plus utile est une inversion du sens des erreurs selon la probabilité de remise faible estimée par P22. Elle persiste à niveau de prédiction comparable. S9 utilise la médiane que P22 extrait de sa distribution, puis perd les probabilités intermédiaires. Je testerais en premier si elles permettent de mieux choisir la décision finale. Pour viser un changement plus important, je testerais ensuite un modèle où la concession minimale et le montant accordé dépendent d'une même variable continue. La troisième piste s'attaque au rôle du prix quand le kilométrage manque.

**Ce qui est acquis.** L'équipe indique 3,01505 sur le public, rang 9, neuvième soumission. L'écart arithmétique à 3,00 est de 0,01505 et celui à 2,70 de 0,31505. Un gain strictement supérieur à ces écarts serait nécessaire sur le même échantillon. Aucune conversion fiable entre amélioration locale et publique n'est disponible.

**Ce qui manque.** Ni les étiquettes privées, ni une confirmation du mélange fixe sur un découpage préservé. Aucun résultat de ce rapport ne prédit un rang et aucune piste proposée n'a été entraînée.

## 2. Traçabilité, références et périmètre

J'ai confronté la [synthèse de transmission](../transmission_astra_20261215/SYNTHESE.md), ses [questions](../transmission_astra_20261215/QUESTIONS_ASTRA.md), [HANDOVER](../HANDOVER.md), le [manifeste](../transmission_astra_20261215/manifest_archive.json), l'archive ZIP et les scripts locaux. Les 144 entrées inventoriées respectent les tailles et SHA-256 annoncés et coïncident avec les fichiers locaux. Le manifeste inclus est la 145e entrée. Les trois empreintes des données officielles et les douze empreintes du [manifeste S9](../submission9/manifest.json) correspondent. Un hachage binaire ne nécessite ni désérialisation d'estimateur ni lecture de valeurs d'identification.

Les calculs utilisent les données officielles, les cinq blocs P22 et P25-bis et la matrice P26. Les seules clés d'alignement sont les positions dans le train et les numéros de pli archivés. Les colonnes d'identité d'annonce et de vendeur et le nombre de messages sont exclus du chargement analytique. Le test sert à vérifier la recette et la disponibilité des variables, jamais à ajuster un modèle. Les deux partitions réservées n'ont été ni construites ni consultées. Aucun script historique n'a été exécuté.

**Définitions.** OOF signifie qu'une annonce reçoit une prédiction d'un apprentissage qui l'exclut. Le résidu signé vaut e = remise réelle − prédiction. Positif, il indique une sous-estimation. La contribution d'un groupe à la MAE vaut sa somme d'erreurs absolues divisée par 5 000. Un gain positif est une diminution de MAE. « Ancien » désigne une immatriculation au plus tard en 2011, suivant les campagnes antérieures.

## 3. Deux versions de S9 à distinguer

Le [finaliseur S9](../submission9/prepare.py) applique 0,50 S8 + 0,25 P22 partagé + 0,25 P25-bis. [P25-bis](../campagne_p25bis/resume.py) sélectionne alpha sur deux sous-plis, avec la première branche de S8 sans correcteur comme approximation du système complet. L'alpha retenu varie entre plis. Sur tout le train, les MAE internes du substitut sont 3,32046 pour 1,5, 3,34186 pour 0,5, 3,34476 pour 5 et 3,36357 pour 15. Le minimum redonne S8.

Sur les 3 000 lignes finales, l'écart maximal P25-bis contre S8 est de 3,55 × 10⁻¹⁵. La formule officielle reproduit exactement les valeurs du CSV, la combinaison fixe à 3,55 × 10⁻¹⁵ près. Le score public ne démontre donc aucun apport distinct de la sélection Ridge finale.

| Pli | Alpha | S8 | P22 seul | P26 adaptatif | S9 fixe | Gain fixe sur S8 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 3,34052 | 3,29068 | 3,26559 | 3,28718 | +0,05334 |
| 2 | 5 | 3,09946 | 3,21813 | 3,08840 | 3,09799 | +0,00147 |
| 3 | 0,5 | 3,04517 | 3,03960 | 3,01016 | 3,00843 | +0,03675 |
| 4 | 1,5 | 2,94798 | 3,06529 | 2,94090 | 2,94090 | +0,00708 |
| 5 | 1,5 | 3,17984 | 3,29530 | 3,16510 | 3,16510 | +0,01473 |
| **Ensemble** | | **3,12259** | **3,18180** | **3,09403** | **3,09992** | **+0,02267** |

[Plis détaillés](plis.csv) · [Analyse P26](../campagne_p26/BILAN.md)

Le gain fixe représente 0,02267 des 0,02856 points observés avec la sélection. L'écart résiduel de 0,00589 ne mesure pas un effet causal d'alpha. Les deux meilleurs plis expliquent 79,46 % du gain fixe. En retirant successivement un pli du calcul, le gain varie de 0,01501 à 0,02797. Il n'y a aucun réapprentissage dans ce contrôle.

L'intervalle corrigé historique [0,00640 à 0,05073] porte exclusivement sur P26 adaptatif. Les OOF sont réutilisées, les apprentissages se chevauchent et les choix antérieurs ont utilisé les mêmes étiquettes. Je ne transpose pas cet intervalle au 75/25 découvert après le calcul complet. Sans identité vendeur dans cet audit, je n'ai pas refait un bootstrap vendeur ni supposé l'indépendance de 5 000 lignes. Le bilan de stabilité est descriptif.

## 4. Ce que démontrent les campagnes P0 à P26

Le niveau de preuve concerne chaque recette testée. Une mauvaise performance ne réfute pas une famille entière de modèles. Les scores sont comparables à l'intérieur des contrastes indiqués.

| Campagnes et sources | Lecture critique | Conséquence |
|---|---|---|
| [P0–P2](../campagne_01/RAPPORT.md) | L'imbrication de la correction modifie peu la référence mais évite d'évaluer un auxiliaire informé par les lignes retenues. Normaliser deux unités gagne 0,05454 en hybride. Convertir directement un prix net en remise donne 10,42587. | Conserver les originaux, les indicateurs de format et l'usage du prix comme information intermédiaire. Le prix dit « net » est construit avec la cible, aucune transaction indépendante n'est observée. |
| [P3](../confirmation_p3/BILAN.md) | Gain de 0,08758 sur la référence stricte, 10 plis favorables sur 10, IC historique [0,04469 à 0,13148]. | Preuve interne la plus convaincante sur des découpages alors préservés. Toujours les mêmes annonces. |
| [P4](../campagne_p4/BILAN.md), [P5](../campagne_p5_exploration/BILAN.md), [P6](../campagne_p6/BILAN.md) | Trois scénarios km gagnent 0,00166 sur deux plis. Le texte de version perd 0,02979. P5 décrit les erreurs. La dispersion par vendeur perd 0,09210 et le correcteur conditionnel 0,00839. | Faible justification pour répéter. Un écran de deux plis ne ferme pas la question de la sélection des km observés. |
| [P7](../campagne_p7/BILAN.md), [P8](../campagne_p8/BILAN.md) | Densité +0,01704, signe instable. QRF et rapport semi-paramétrique perdent 0,482 et 0,683 sur deux plis. | Écarter ces recettes. Les représentations de prix changent en même temps que l'architecture. |
| [P9](../campagne_p9/BILAN_COMPLET.md), [P10](../campagne_p10/BILAN.md), [P11](../campagne_p11/BILAN.md) | λ = 2 perd sur cinq plis malgré le premier écran. Rang 2 seul +0,01067 incertain. P11 dépend de la transférabilité du km artificiellement masqué. | Aucun motif de régler à nouveau les mêmes paramètres. Une imputation réaliste parmi les km déclarés peut échouer sur les absences réelles. |
| [P12](../campagne_p12/BILAN.md) | Le 50/50 améliore S5 de 0,03033 mais S6 de 0,01966. L'IC simultané contre S6 inclut zéro. S7 améliore le public de 0,01590. | La diversité a une valeur. Le choix des poids sur des OOF déjà calculées reste dépendant des étiquettes des autres plis. |
| [P13 et bis](../campagne_p13/CLOTURE.md), [P14](../campagne_p14/BILAN.md), [P15](../campagne_p15/BILAN.md) | La convergence de P13-bis n'efface pas le déficit de 0,47422 sur un pli. P14 change les entrées et impose une queue paramétrique. P15 n'agit sur aucune ligne. | Rejeter ces implémentations. Une politique qui s'abstient partout ne teste pas la valeur des corrections. |
| [P16](../campagne_p16/P16.html), [P17](../campagne_p17/BILAN.md), [P18](../campagne_p18/BILAN.md) | Les paires sont descriptives. Le contrôle pertinent du retrait de l'entretien est sa branche intacte. Le mélange P17 perd 0,01537 avec incertitude. Seules 136 annonces sont modifiables dans P18. | Conserver l'entretien. Même une correction parfaite de ces 136 annonces valait au plus 0,05843 sur P12. |
| [P19](../campagne_p19/run_p19.py) | Dans le script archivé, les fonctions Ridge remplacées pour C restent actives au début du pli suivant jusqu'au bloc final externe. B seul au pli 1 puis B+C aux plis suivants. | Le score B ne tranche pas l'hypothèse isolée. C reste défavorable. Ne pas relancer sans vérifier l'invariance à l'ordre des variantes. |
| [P20-A](../campagne_p20/BILAN_P20_A.md), [B](../campagne_p20/BILAN_P20_B.md), [C](../campagne_p20/BILAN_P20_C.md), [D](../campagne_p20/BILAN_P20_D.md) | Séparer A/B gagne 0,02190 contre S5. Retirer le correcteur coûte 0,03744 sur 5/5. Nyström perd 0,30114. Diversifier toutes les partitions gagne 0,01723 contre P12. | Correction utile dans la configuration évaluée. A et D étaient trop faibles seules pour le seuil historique, leur complémentarité restait ouverte. |
| [P21](../campagne_p21/BILAN_P21_A_PHASE1.md) | S8 gagne 0,03811 contre P12 sur 170319, 5/5 et IC simultané positif. Gain public de 0,01697 contre S7. | Généralisation encourageante du mélange, sans attribution séparée à A ou à D. |
| [P22](../campagne_p22/BILAN.md) | P22 partagé seul perd 0,05921. À 50 % il gagne 0,01987 sur deux plis sur cinq. À 25 % les cinq plis deviennent favorables. | La diversité est démontrée sur ces archives. L'optimalité des poids et la calibration ne le sont pas. |
| [P23](../campagne_p23/BILAN.md), [P24](../campagne_p24/BILAN.md) | P23 ne remplace que la branche A/B, le mélange perd 0,00487. P24 perd sur cinq plis, même son meilleur candidat individuel reste à 3,21309. | Arrêter ces variantes. Le test P23 dilue l'effet du remplacement. P24 réfute le lissage essayé. |
| [P25](../campagne_p25/BILAN.md), [P25-bis](../campagne_p25bis/BILAN.md), [P26](../campagne_p26/BILAN.md) | Gains de 0,00632 en mélange capacité et 0,00955 en sélection alpha. Sélection interne approximée sur une branche. Tous les alpha fixes n'ont été évalués complètement qu'au premier pli. | Les essais ne prouvent pas que les hyperparamètres sont optimaux. Le rendement constaté ne justifie pas une grande recherche. |

**Correction de lecture historique.** Les interactions de [research_features.py](../../kit/research_features.py) comparant la catégorie à « professional » valent zéro puisque la valeur réelle est « dealer ». Les chemins de S8 et P22 invoquent la famille age_price et les références relatives. Ces trois interactions des familles seller/firm ne sont pas activées ici. [P22](../campagne_p22/run.py) construit explicitement ses interactions avec dealer/private. Le problème fragilise les essais historiques concernés. Aucune correction de S9 n'en découle.

**Risque de fuite.** Les appels inspectés masquent la cible externe, reconstruisent les valorisations hors pli et excluent les messages. Le calcul de prix net à partir de la cible est légitime seulement à l'intérieur des lignes d'apprentissage autorisées. Je n'ai pas relevé de réutilisation directe de la cible externe dans la recette S9 inspectée. Cette revue statique n'est pas un test d'invariance par réentraînement. Les fonctions historiques utilisent aussi des objets globaux, d'où l'intérêt de passer les tableaux explicitement.

## 5. Anatomie des erreurs du mélange fixe

![Contribution des quatre populations](pertes.svg)

| Vendeur et statut | Km | n | MAE | Contribution | Moyenne e | Médiane e | Gain sur S8 |
|---|---|---:|---:|---:|---:|---:|---:|
| Pro négociable | connu | 1 211 | 2,715 | 0,658 | +0,964 | −0,004 | +0,017 |
| Pro négociable | absent | 224 | 6,447 | 0,289 | +2,217 | −0,152 | +0,029 |
| Particulier négociable | connu | 1 949 | 3,046 | 1,187 | +0,334 | −0,039 | +0,027 |
| Particulier négociable | absent | 410 | 5,890 | 0,483 | +0,793 | +0,045 | +0,062 |
| Pro ferme | connu | 520 | 0,441 | 0,046 | +0,440 | 0 | −0,001 |
| Pro ferme | absent | 88 | 1,865 | 0,033 | +1,832 | 0 | −0,017 |
| Particulier ferme | connu | 504 | 2,845 | 0,287 | +2,711 | 0 | −0,022 |
| Particulier ferme | absent | 94 | 6,258 | 0,118 | +5,957 | 0 | +0,229 |

[Populations](populations.csv) · [Statuts](statut.csv) · [Cohortes](cohortes.csv) · [Répartition par cible](cible.csv)

Les particuliers négociables portent 53,9 % de la perte. Le premier poste est celui où le kilométrage est présent. Les 492 négociables anciens sans km portent néanmoins 0,64339 point, soit 20,8 % du total pour 9,84 % des lignes. Chez eux, la MAE atteint 7,180 pour 168 professionnels et 6,206 pour 324 particuliers. Le gain fixe sur S8 vaut 0,05815 sur le segment, contre 0,09100 pour la procédure P26. La médiane signée globale de ce segment est −0,107 malgré une moyenne de +1,423. Une majoration systématique est mal motivée.

Les 517 remises d'au moins 15 % coûtent 1,07227 point, dont une MAE moyenne de 10,370 et un résidu moyen de +10,214. Le mélange fixe y perd 0,04469 contre S8. Il perd aussi 0,03106 sur les zéros, mais gagne 0,11161 entre 5,1 et 10 %. Ces groupes sont définis par la réponse réelle. On ne peut pas les choisir au test. Au total, e moyen vaut +0,991 et sa médiane zéro. Une longue queue suffit à produire ce contraste.

### Les erreurs communes sont le problème principal

Les résidus S8 et P22 ont une corrélation de 0,9211 et leurs pertes absolues de 0,8972. Chez les anciens négociables sans km, la première monte à 0,9315. P25-bis atteint 0,9915 avec S8 sur l'ensemble.

| Situation des deux prédictions par rapport à Y | n | Gain apporté à la MAE totale par le mélange fixe |
|---|---:|---:|
| Strictement de part et d'autre | 421 | +0,03570 |
| Strictement du même côté | 3 025 | −0,02611 |
| Au moins une exacte | 1 554 | +0,01309 |

Sur les 3 025 cas du même côté, la perte de S9 fixe représente 2,95489 des 3,09992 points. **940 annonces** présentent deux erreurs dans le même sens d'au moins 5 points chacune. Elles absorbent 1,93781 point global. Pour 296 annonces, ce seuil dépasse ou atteint 10 points et le coût vaut 0,93115. Même quand les branches sont à moins d'un point l'une de l'autre, leurs 2 969 lignes coûtent 1,38318 point. Un consensus ne suffit pas à garantir la justesse.

À l'inverse, sur les 276 négociables où l'écart entre branches dépasse quatre points, le mélange gagne 0,218 en moyenne contre S8. Le désaccord est observable au test. Choisir quelle branche croire reste à démontrer. [Détail des désaccords](distance.csv) · [Totaux](totaux.csv)

### Ce que permettent et interdisent les bornes

Pour chaque annonce, la distance entre Y et l'intervalle des deux prédictions est la plus petite erreur de toute combinaison convexe, même avec les meilleurs poids propres à cette annonce.

| Oracle rétrospectif | MAE minimale observée |
|---|---:|
| Choisir la meilleure extrémité S8 ou P22 en connaissant Y | 2,58456 |
| Projeter Y sur leur intervalle | 2,53508 |
| Ajouter la branche P25-bis variable des plis | 2,46257 |

La troisième ligne n'est pas représentative de la diversité du fichier envoyé. Pour atteindre 2,70 *localement* avec les deux branches, il faudrait capturer 70,8 % de leur gain oracle de 0,56484. Sur les seuls 492 anciens sans km, une projection parfaite gagnerait 0,10746 au global. Atteindre 3,00 localement par ce seul moyen demanderait presque tout ce potentiel. Les bornes concernent les prédictions actuelles, sans rien dire du minimum théorique avec les données brutes.

## 6. Revenir au mécanisme économique

### Trois observations différentes peuvent produire de petites remises

Le train contient 1 787 zéros, 542 valeurs égales à 0,3, aucune entre les deux, puis 2 671 valeurs supérieures. Toutes les cibles sont au dixième. Une absence de remise, une concession minimale déclarée et un montant continu arrondi sont compatibles avec ces faits. Une valeur positive plafonnée par le bas l'est également. Les données ne révèlent ni la règle de génération ni les intentions des vendeurs.

Chez les négociables, le taux de zéros vaut 42,0 % pour les professionnels et 7,2 % pour les particuliers. Parmi les remises supérieures à 0,3, leurs médianes deviennent 7,50 et 8,15. Chez les pros, la fréquence du zéro croît de 18,3 % à 51,6 % entre 0–2 et 6–10 photos. P22 en prévoit 19,2 % et 49,8 %. Une grande partie de ce signal est donc déjà absorbée. [Photos](photos.csv)

Chez les prix fermes, S8 impose zéro. P22 amène le mélange au-dessus de zéro pour 77 annonces OOF et 61 du test. Parmi les 77, 40 ont effectivement une remise positive. Le gain sur les 1 206 fermes n'est que de 0,00713, soit 0,00172 sur la MAE totale. Seuls deux plis ont une somme de gains positive dans cette population. Une stratégie dédiée aux fermes est trop fragile à ce stade.

### Un contraste commercial différent du refus de remise

Sur les 3 022 négociables à remise positive, la part de 0,3 varie entre 3,7 % à Tétouan et 28,3 % à Casablanca. Sur dix villes, sa corrélation de rang avec la médiane des remises strictement supérieures à 0,3 vaut −0,84. P22 classe déjà les dix villes dans le bon ordre pour cette part moyenne conditionnelle. Dix unités agrégées ne constituent pas une preuve individuelle.

J'ai comparé Marrakech et Casablanca après stratification par cohorte, type de vendeur, absence de km, photos, entretien et quintile de prix. Les 171 strates communes couvrent 372 et 824 lignes, pondérées par le plus petit effectif de chaque strate. Les zéros sont presque identiques, 20,7 % contre 21,2 %. Les remises de 0,3 représentent 6,9 % contre 21,3 %, celles d'au moins 15 % représentent 18,4 % contre 6,6 %. Les remises moyennes sont 7,80 et 4,42, contre des moyennes S9 de 6,63 et 4,21. Comparaison exploratoire choisie après inspection, sans contrôle complet des véhicules.

La cohorte apporte un contre-exemple à une simple explication par arrondi. Parmi les 251 négociables positifs immatriculés jusqu'en 2005, 26 sont à 0,3 et aucun entre 0,4 et 1,5. Sur 819 à partir de 2016, ces effectifs sont 210 et 68. Un modèle de plancher continu doit rivaliser avec une concession minimale distincte. [Villes](villes.csv) · [Plancher](plancher.csv)

L'entretien déclaré « non » reste associé à des sous-estimations. À vendeur, cohorte, présence km, photos et tranche de probabilité faible comparables, l'écart du signe moyen entre « non » et « oui » est +0,123 sur 111 strates communes. L'écart de fréquence des grandes remises vaut +4,98 points. Ce contrôle utilise une probabilité estimée qui incorpore déjà l'entretien. Il renseigne sur l'erreur conditionnelle et ne mesure pas l'effet causal de l'entretien. Une correction constante par statut d'entretien aurait un potentiel oracle faible.

### La sélection des kilométrages mérite plus d'attention que leur imputation

Les km manquent sur 816/5 000 lignes du train et 462/3 000 du test. Parmi les anciens négociables, les proportions sont de 492/1 442 et 289/813. Le taux de manque passe de 50 % en 2004 (108 annonces) à environ 0,5 % en 2018 (392). Il n'est pas indépendant de l'année. Cela ne suffit pas à conclure à une absence dépendant du vrai kilométrage non observé.

Dans 105 strates communes d'année, type de vendeur et quintile de prix, couvrant 626 absences et 2 333 km déclarés, les taux pondérés de grandes remises sont 29,3 % et 17,1 %. Les MAE sont 5,96 et 3,98. Les signes moyens sont pourtant −0,049 et −0,046. On distingue la difficulté, beaucoup moins la direction d'une correction.

Sur les anciens négociables appariés par marque, modèle, année et type de vendeur, le rapport médian des prix absent/connu vaut 0,807 dans le train (304 paires), 0,817 dans le test (89 paires). Parmi les 65 paires train à distance logarithmique de prix ≤ 0,15, les remises moyennes sont 9,49 et 6,86. Sur les 175 où le prix sans km est nettement inférieur, elles passent à 10,43 et 10,03. Les paires partagent des lignes et ne contrôlent pas la version ni l'état effectif. Elles suggèrent une interaction avec le prix relatif. Les 89 paires test ne couvrent que 66 annonces sans km. Exiger une paire exacte reproduirait le défaut de couverture de P18. [Contrastes](contrastes.csv) · [Paires](paires.csv) · [Anciens](anciens.csv)

### Information redondante et information perdue

- Parmi les négociables, les corrélations de rang km–année, année–prix et cylindrée–puissance fiscale valent −0,842, +0,741 et +0,928. Le volume vendeur est lié à la longueur de description (+0,512) et aux photos (+0,387). Les effets bruts ne s'additionnent pas. Les valeurs manquantes sont exclues paire par paire.
- Les corrections historiques touchent 63 prix et 229 cylindrées du train, 34 et 118 dans le test. Les prix normalisés et les km renseignés tombent sur une grille de 500. La grille ne démontre aucun lien additionnel avec la remise.
- Sur 3 332 versions renseignées, 2 971 sont distinctes et la plus fréquente apparaît cinq fois. Le seuil 10 dans le HGB dense élimine l'identité individuelle. La Ridge conserve la structure modèle. Les catégories natives P22 n'ont pas le même encodage. Ce constat ne justifie pas de mémoriser des versions rares.
- Les nombres de messages sont exclus. Ni leur absence au test ni l'absence de variables sur l'acheteur ne permettent de calculer un plafond statistique universel.

[Années](annees.csv) · [Rangs](rangs.csv) · [Kilométrage](km.csv) · [Entretien](service.csv) · [Interactions](commerce.csv)

## 7. Information perdue entre P22 et S9

### Une inversion du signe des erreurs utilisable comme hypothèse

Notons p₀ la probabilité de zéro, pₘ celle de 0,3 conditionnellement à une remise positive, et L = p₀ + (1−p₀)pₘ. L est la probabilité estimée d'une remise ≤ 0,3. P22 utilise les trois grandeurs. S9 reçoit uniquement la médiane finale de P22. Deux distributions très différentes peuvent partager cette médiane.

![Sens du résidu selon la probabilité de faible remise](gradient.svg)

| L chez les négociables | n | Fréquence réelle ≤ 0,3 | Sous-estimation S9 | Médiane e | Contribution MAE |
|---|---:|---:|---:|---:|---:|
| ≤ 10 % | 843 | 4,4 % | 57,5 % | +0,843 | 0,724 |
| 10–25 % | 1 043 | 16,3 % | 51,4 % | +0,118 | 0,839 |
| 25–50 % | 912 | 39,9 % | 44,0 % | −0,450 | 0,670 |
| 50–75 % | 595 | 64,7 % | 42,2 % | −0,104 | 0,289 |
| > 75 % | 401 | 86,8 % | 32,4 % | −0,008 | 0,096 |

À L ≤ 10 %, les sous-estimations dépassent les surestimations dans chacun des cinq plis. Entre 25 et 50 %, c'est l'inverse sur les cinq. Les médianes proches de zéro des deux dernières lignes rappellent que fréquence du signe et gain potentiel sont différents.

Chez les particuliers négociables auxquels S9 attribue plus de 5 et jusqu'à 9 points, les résidus médians passent de +1,004 si L ≤ 10 % (249 annonces) à −2,071 entre 25 et 50 % (81 annonces). À plage de prédiction, vendeur, cohorte et disponibilité km semblables, les sous-estimations passent de 61,5 à 44,1 % sur 35 strates communes. Le chevauchement est limité, la somme des minima par cellule vaut 163. L'association est compatible avec une perte d'information dans l'agrégation. L'interaction a été remarquée sur les mêmes données.

[Gradient](gradient.csv) · [Par pli](gradient_plis.csv) · [À prédiction comparable](gradient_prix.csv)

### Localisation exacte de l'erreur de calibration

Quand L < 0,5, le quantile demandé à la partie Y > 0,3 vaut τ = (0,5−L)/(1−L). La prédiction P22 est q. On peut mesurer la couverture au rang effectivement demandé, même si les neuf quantiles intermédiaires n'ont pas été sauvegardés. Pour chaque ligne de cette région, avec I l'indicatrice de Y ≤ 0,3,

**1{Y ≤ q} − 0,5 = (1−τ)(I−L) + (1−I)(1{Y ≤ q}−τ).**

La première composante vient des masses basses et la seconde de la distribution restante. Cette identité est vérifiée numériquement. Elle décompose un défaut de couverture, pas des points de MAE. Aucune égalité Y = q n'apparaît sur les 2 860 décisions dans cette région.

![Diagnostic de la distribution au-dessus de 0,3](couverture.svg)

| Rang demandé | Décisions | Y > 0,3 | Rang moyen parmi elles | Couverture observée | Écart masses¹ | Écart montant¹ |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 % | 81 | 40 | 2,9 % | 7,5 % | +2,0 | +2,3 |
| 5–20 % | 348 | 201 | 13,7 % | 26,9 % | +0,1 | +7,6 |
| 20–35 % | 635 | 408 | 28,7 % | 40,2 % | +4,2 | +7,4 |
| 35–50 % | 1 796 | 1 610 | 43,6 % | 41,1 % | −0,6 | −2,2 |

¹ Points de fréquence sur toutes les décisions de la ligne. Les deux colonnes du milieu ne portent que sur les annonces dont Y > 0,3.

**Découverte principale.** Dans chacune des deux tranches entre 5 et 35 %, la couverture excède le rang attendu sur chacun des cinq plis. Pour 5–20 %, la masse faible vaut 42,14 % prédits contre 42,24 % observés. Recalibrer uniquement les probabilités de zéro ne suffit donc vraisemblablement pas. Une couverture trop forte signifie que le montant prédit dépasse trop souvent la valeur réelle. À l'inverse, le dernier groupe présente une légère sous-couverture.

P22 ajuste neuf quantiles indépendants, les trie et interpole. Comme τ ≤ 0,5, les quatre niveaux strictement supérieurs à 0,5 ne servent directement à la décision que si le tri change les rangs. Les archives ne permettent pas de mesurer ces croisements, d'isoler un problème d'interpolation ou de vérifier la calibration de chaque quantile brut. L'effet d'un changement de q sur le mélange final est atténué par son poids de 25 %. [Calibration des masses](calibration.csv) · [Décomposition complète](queue.csv)

### Quelle marge de progrès reste-t-il pour une correction simple ?

Pour un groupe de résidus triés, le minimum de la somme des écarts absolus après un décalage constant libre est la somme de la moitié supérieure moins celle de la moitié inférieure, en ignorant l'élément central si l'effectif est impair. Ce calcul d'ordre ne nécessite aucun entraînement. Il donne le **meilleur gain rétrospectif** d'un décalage par groupe, sans bornage, sur les seuls négociables, ramené aux 5 000 lignes.

| Partition des négociables | Meilleur gain possible avec ces décalages |
|---|---:|
| 2 statuts vendeur | 0,00012 |
| 3 tranches de photos | 0,00076 |
| 10 villes | 0,00088 |
| 3 états d'entretien | 0,00194 |
| 8 cohortes × présence km | 0,00361 |
| 5 tranches du score fixe | 0,00907 |
| 5 tranches de L | **0,01705** |
| 20 cellules occupées de L × score fixe | **0,04536** |

Les cellules les plus fines descendent à une ligne. Le dernier chiffre surestime donc fortement la capacité d'une correction à généraliser. Ce n'est pas la borne d'une fonction continue ni d'une architecture réapprise. Sur les 463 sorties dans l'intervalle ouvert (0, 0,3), choisir le meilleur des deux bords en connaissant Y gagnerait au plus 0,01241. Un simple arrondi au bord le plus proche ne peut gagner plus de 0,00721 par l'inégalité triangulaire. [Bornes](bornes.csv)

## 8. Reproductibilité et décision

| Besoin | Ce qui est possible aujourd'hui |
|---|---|
| Refaire les scores OOF | Oui, sans modèle, à partir des archives par pli et des cibles officielles. |
| Reconstituer les valeurs envoyées | Oui, vérification exacte avec la formule officielle sur les sorties des branches. L'ordre et les identifiants relèvent du [contrôle historique](../submission9/CONTROLE_AVANT_ENVOI.md). |
| Prédire une nouvelle annonce avec les estimateurs originaux | Impossible avec les seules sorties S9. Le joblib historique S5 ne contient pas les estimateurs S9. |
| Examiner les quantiles bruts, feuilles et transformations apprises | Les tableaux manquants ne sont pas récupérables à l'identique par inversion de la médiane. Les probabilités P22 sont disponibles pour le développement, pas dans le NPZ de soumission. |
| Reconstruire la recette | Possible en principe sur une copie isolée avec les CSV officiels, le verrou de dépendances et les références S8. Le finaliseur refuse l'écrasement. La parité après réentraînement reste à vérifier. |

Le précédent incident numérique P20-A est pertinent. Deux calculs équivalents de log-prix ont engendré jusqu'à 1,85 point de différence finale sur un contrôle S5 avant restauration de l'ordre historique. Il faut préserver l'ordre des opérations, les versions réellement exécutées, les threads et les partitions. Plusieurs modules fixent eux-mêmes des variables de parallélisme. Une graine seule ne garantit pas une reproduction bit à bit.

Lors d'un futur calcul autorisé, conserver sous un chemin neuf les transformations, catégories, imputations, auxiliaires des sous-plis nécessaires à l'inférence, prédicteurs finaux, correcteurs, têtes de probabilité, quantiles avant/après tri, poids, conventions et versions. Recharger hors processus et comparer chaque étage à des vecteurs témoins. Un éventuel réentraînement serait une reconstruction datée, jamais l'original restauré.

**Conclusion.** Le test prioritaire consiste à utiliser l'information de distribution au moment de décider la médiane. La recherche d'un gain structurel doit ensuite remettre en question la séparation entre concession minimale et montant. La [feuille de route](PLAN.md) fixe les témoins, coûts, règles d'arrêt et conditions d'une éventuelle confirmation. Aucune campagne n'a été lancée.

### Refaire uniquement l'audit

Depuis la racine du projet, exécuter `.\.venv-windows\Scripts\python.exe -B research/campagne_p27_audit_astra/audit.py`. Le script lit les fichiers locaux et régénère uniquement les tableaux, contrôles et figures P27. Il n'importe aucun module d'entraînement du projet. Les CSV utilisent le point décimal. Dans les noms de colonnes, fixed désigne le mélange 75/25, proc la procédure P26, low l'événement Y ≤ 0,3, under et over les fréquences de sous-estimation et de surestimation strictes. Le suffixe 0 désigne les négociables, le suffixe 1 les prix fermes. Les cellules vides correspondent à des quantités non définies. Les figures et effectifs proviennent de ce script.
