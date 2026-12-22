# P68 · Une remise nulle et une concession minimale ont-elles la même géographie ?

**NHXDS · 18 décembre 2026 · Audit de rupture, sans entraînement**

[Les 100 erreurs négociables](top100_negociables.csv) · [Propositions et critères de décision](PROPOSITIONS.md) · [Calculs reproductibles](audit.py)

## Décision en une minute

**Conserver S11 et demander en priorité un test d'un modèle probabiliste spatial autonome.** La proximité géographique relie très fortement les concessions de 0,3 %, beaucoup moins les refus à 0 %. Le phénomène subsiste sur les montants au-dessus de 0,3. La formule de S11 fusionne ces mécanismes dans une moyenne et la répercute de façon additive. Je propose de les estimer conjointement, en laissant le lieu agir différemment sur chacun.

La seconde possibilité consiste à remplacer la notion de « juste prix » ponctuel par la **distribution des prix de véhicules comparables** et à modéliser la dépendance entre rang de prix et rang de concession. Son potentiel est plus incertain. Sur les groupes rares, un rang brut est trop instable pour justifier une décision. Je ne lancerais pas les deux en parallèle.

**P67 n'a pas livré l'analyse demandée des 100 pires erreurs négociables.** P68 la fournit. Les 100 cas réunissent 85 sous-estimations et 15 surestimations, ces dernières toutes à remise réelle nulle. Les trois sorties S8, P22 et S11 se trompent du même côté sur chacune des 100 lignes. Le poids des branches explique peu de ces erreurs.

Le public communiqué donne 2,90427 pour S11 et 2,54699 pour le meilleur concurrent observé, soit **0,35728** d'écart. Sans prédictions appariées, on ne peut en déduire ni la méthode gagnante, ni une variable manquante, ni le risque privé. L'écart S11 entre développement et public est de 0,08657. Il ne constitue pas un facteur de conversion.

## 1. Ce que fait le code réel

### De l'annonce à S11

1. [S8](../submission8/prepare.py) combine à 50 % une branche où l'écart de prix affiché A et la concession logarithmique B sont séparés, et à 25 % chacune deux branches à marge nette avec découpages internes différents. [La Ridge](../campagne_01/decote.py) utilise notamment modèle, année, interactions moteur et km. La marge est approximativement A + B par linéarité, à la tolérance du solveur près. Le marché LightGBM, le HGB médian et la correction de résidus ajoutent d'autres représentations. Les prix fermes sont forcés à zéro dans S8.
2. [P22 partagé](../campagne_p22/run.py) apprend le zéro, puis 0,3 conditionnellement à une réponse positive et neuf quantiles conditionnels au-delà de 0,3. Il inverse la distribution à 50 %. [S9](../submission9/prepare.py) avait trois termes, mais P25-bis complet reproduit S8. La recette effective est 0,75 S8 + 0,25 P22. Cette identité est vérifiée sur les 5 000 OOF de développement. Les modèles P22 incluent les fermes.
3. [P45](../campagne_p45/run.py) évalue la correction adaptative. Le [finaliseur S11](../campagne_p46/prepare_s11.py) charge les sorties S9 déjà calculées, vérifie leurs empreintes et appelle [adaptive](../campagne_p46/run.py). Pour chaque annonce négociable, il prend au plus les 20 voisins du train les plus proches à distance euclidienne strictement inférieure à 0,04 degré, dans la même ville, négociables et de vendeur différent. Tri stable, sans conversion en kilomètres.

Pour n voisins et une prédiction initiale b, S11 retourne, après bornage entre 0 et 100,

**b + 0,5 × n/(n+5) × (moyenne des remises voisines − moyenne des remises négociables de la ville).**

La moyenne de ville inclut le vendeur s'il y est présent. L'exclusion vise les voisins. Sans voisin ou pour un prix ferme, b est conservé. À 20 voisins, le coefficient effectif vaut 0,4. Il ne dépend ni de la dispersion des remises ni du degré de confiance dans l'estimation individuelle.

Le [manifeste S11](../campagne_p46/submission11_manifest.json) a permis de vérifier en lecture seule les deux CSV officiels train/test, les CSV S9/S11 et les deux scripts P46. Les OOF utilisées sont celles de P45, variante adaptive, sur 220319. Les positions P22 et leurs prédictions S8/P22 recoupent exactement les plis et la base S9 à 10⁻¹² près. Cet audit ne réentraîne pas la chaîne. S9 n'a pas sérialisé ses estimateurs complets. On peut vérifier les sorties conservées sans pouvoir inférer directement sur de nouvelles annonces. Le [contrôle P28](../campagne_p28/BILAN.md) documente cette distinction.

### Généralisation effectivement observée

| Pli de développement | S9 fixe | S11 | Gain | Nombre des 100 pires |
|---|---:|---:|---:|---:|
| 1 | 3,28718 | 3,20976 | +0,07742 | 24 |
| 2 | 3,09799 | 2,95952 | +0,13848 | 22 |
| 3 | 3,00843 | 2,92926 | +0,07917 | 20 |
| 4 | 2,94090 | 2,80180 | +0,13909 | 16 |
| 5 | 3,16510 | 3,05388 | +0,11123 | 18 |
| **Total** | **3,09992** | **2,99084** | **+0,10908** | **100** |

[Plis](plis.csv) · [Populations](vendeurs.csv) · [Contrôles](controles.json)

Le gain public S9→S11 vaut 0,11078. Cette proximité avec le gain local est encourageante, sans garantir que le prochain écart se transférera. Le gain local par annonce négociable est de 0,20682 chez les 2 359 particuliers et de 0,04008 chez les 1 435 professionnels. Les particuliers apportent environ 89,5 % du progrès total. Les 1 206 fermes restent à une MAE de 2,00307, soit 0,48314 point global.

### Trois hypothèses implicites à abandonner

- **Le prix net reconstruit mesurerait la valeur intrinsèque.** La cible auxiliaire log(P × (1−Y/100)) combine deux quantités, dont la remise à expliquer. Elle est utilisable hors pli, mais ne permet pas d'identifier une valeur indépendante. P50 montre qu'améliorer cette cible ne suffit pas à améliorer Y.
- **Une moyenne de médianes serait la meilleure réponse MAE.** La décision optimale est un quantile à 50 % de la loi conditionnelle. La médiane d'un mélange ne se calcule généralement pas en moyennant les médianes. Pour déplacer à la hausse une décision m, il faut Pr(Y > m | X) > 1/2 au premier ordre. L'amplitude d'une poignée d'erreurs ne suffit pas.
- **Le marché local se résumerait à une translation.** Le transfert d'un décalage moyen vers une médiane est exact pour certaines familles de translation. Une variation de la masse à 0,3 peut faire basculer la médiane brutalement sans changement équivalent de moyenne. L'âge, les km et la ville peuvent aussi modifier la dispersion.

## 2. P67 et les 100 pires erreurs

Le [protocole P67](../campagne_p67/PROTOCOLE.md) et son [bilan](../campagne_p67/BILAN.md) précisent qu'une première exploration OOF a été écartée, puis que les résultats ont été refaits sur les seuls CSV. Les trois scripts et les fichiers finaux ne contiennent ni classement des 100 erreurs ni analyse correspondante. [P65](../campagne_p65/BILAN.md) avait livré 50 erreurs tous statuts, dont 33 fermes. On ne peut pas savoir ce qui a été consulté dans un brouillon non conservé. **Le livrable vérifiable manquait.**

### Reconstitution P68

Filtrer d'abord les 3 794 annonces avec prix négociable. Trier ensuite par |Y−S11| décroissant. Le seuil du rang 100 est 13,31004 et le rang 101 vaut 13,29351. Aucune ambiguïté au seuil. Le [classement des 100 lignes](top100_negociables.csv) donne les caractéristiques utiles, prédictions et erreurs, sans identifiants d'annonce ou de vendeur, ni coordonnées individuelles. Le signe de e = Y−S11 est positif en cas de sous-estimation. Le gain est |Y−S9|−|Y−S11|.

| Direction | n | Y médian | S11 médian | MAE | Contribution sur 5 000 |
|---|---:|---:|---:|---:|---:|
| Sous-estimation, professionnels | 50 | 23,9 | 6,40 | 17,78 | 0,17780 |
| Sous-estimation, particuliers | 35 | 27,3 | 11,86 | 15,74 | 0,11018 |
| Surestimation, professionnels | 8 | 0 | 15,13 | 15,29 | 0,02446 |
| Surestimation, particuliers | 7 | 0 | 13,97 | 15,59 | 0,02183 |
| **Total** | **100** | **24,2** | **10,97** | **16,71** | **0,33427** |

- 83 remises atteignent 15 %, 15 valent zéro, aucune ne vaut 0,3. Les 100 représentent 11,18 % de toute la perte et 13,33 % de la perte des négociables.
- 82 sont anciennes (année ≤ 2011), 61 sans km, 54 cumulent les deux. Parmi les 168 professionnels anciens sans km, **31** figurent dans les 100, contre 23/324 particuliers comparables. Parmi les 1 364 particuliers récents à km connus, on n'en trouve que deux.
- 88 figurent aussi parmi les 100 pires S9 négociables. S11 améliore 63 des 100 et gagne en moyenne 0,44034 sur cette sélection. Une sélection par l'erreur S11 ne permet pas une comparaison impartiale des deux modèles.
- Chez les 50 professionnels sous-estimés, la probabilité médiane de zéro de P22 est 41,8 %, contre 4,3 % chez les 35 particuliers sous-estimés. Le risque de confondre refus et concession importante paraît plus prononcé chez les premiers. La présence d'une grosse remise réelle ne prouve pas qu'il aurait fallu la prédire.

[Types d'erreur](types_extremes.csv) · [Dénominateurs des huit groupes](risques.csv) · [Classes de prédiction](previsions.csv)

### Pourquoi le classement ne fournit pas une stratégie

Annuler toutes ces erreurs sans en créer une seule ailleurs donnerait **2,65657 localement**. Cette borne rétrospective suppose la connaissance des réponses. Même en choisissant pour chaque ligne la meilleure combinaison convexe de S8, P22 et S11, la MAE des 100 resterait **15,60081**. Le gain global maximal d'une telle intervention limitée aux 100 serait **0,02225**. Toute extrapolation au public serait injustifiée.

Sur tous les négociables, les trois sorties se trompent strictement du même côté sur 2 679 lignes, responsables de 2,32440 points globaux. Le meilleur décalage constant rétrospectif pour chacune des huit cellules vendeur × ancienneté × absence km ne récupère que **0,00113** au global, sans bornage. Ce calcul utilise l'identité minₐ Σ|e−a| = somme de la moitié haute − somme de la moitié basse des résidus triés, élément central omis si nécessaire. Les profils identifient le risque d'erreur, beaucoup moins sa direction.

## 3. Résultat de rupture potentiel · décomposer la dépendance spatiale

![Comparaison des indices spatiaux pour les particuliers négociables](espace.svg)

[P51](../campagne_p51/BILAN.md) avait établi que les résidus restaient spatialement corrélés. La question nouvelle est de savoir **quelle partie de la distribution se déplace**, et si le phénomène reste présent après exclusion des deux concentrations pour le seul diagnostic.

J'ai utilisé en priorité les particuliers négociables. Les bilans P39/P41 établissent que leurs vendeurs ne se répètent pas. Les paires sont de même ville et même pli externe. Ainsi les deux réponses sont absentes du train externe commun. La proximité est définie par 0 < distance < 0,01° et le contraste éloigné par 0,03° ≤ distance < 0,06°. Les coordonnées identiques sont écartées. L'analyse utilise les degrés bruts pour rester comparable aux études du dépôt.

Chaque variable est centrée sur sa moyenne de ville dans la population étudiée. L'indice symétrique est 2Σxᵢxⱼ / Σ(xᵢ²+xⱼ²). Il mesure la ressemblance des écarts au niveau urbain. Il ne s'agit pas d'une corrélation de Pearson calculée après recentrage sur les extrémités des paires.

| Variable | Proche, 1 418 paires | Éloigné, 25 409 paires | Plage centrale de 95 % du placebo proche |
|---|---:|---:|---:|
| Log-prix normalisé | +0,012 | 0,000 | [−0,045 à +0,043] |
| Année | +0,010 | −0,008 | [−0,043 à +0,027] |
| Remise nulle | −0,039 | +0,001 | [−0,051 à +0,044] |
| **Remise exactement 0,3** | **+0,368** | **−0,023** | **[−0,056 à +0,057]** |
| Indicateur 0,3 moins probabilité P22 | +0,260 | −0,019 | [−0,053 à +0,058] |
| Indicateur zéro moins probabilité P22 | −0,022 | +0,004 | [−0,050 à +0,044] |
| Résidu S9 | +0,274 | −0,018 | [−0,037 à +0,065] |
| Résidu S11 | +0,185 | −0,005 | [−0,035 à +0,063] |
| Signe du résidu S11 | +0,061 | −0,007 | [−0,043 à +0,057] |
| Résidu S11 quand les deux Y > 0,3 | +0,193 | +0,014 | [−0,044 à +0,085] |

La dernière ligne porte sur 876 et 13 630 paires. Les 1 418 paires proches concernent 1 475 observations distinctes. Les 499 permutations déplacent les positions dans chaque ville × pli × ancienneté × disponibilité km, à OOF fixes. Elles préservent la géométrie et le chevauchement des paires. La plage est une distribution de référence conditionnelle, **pas un intervalle de gain**, ni un test corrigé de tous les choix faits depuis P0. Les lignes spatialement proches partagent potentiellement une partie de leur apprentissage et des voisins. L'indice sur la cible brute permet de constater une structure indépendante de ce dernier artefact.

L'indice du 0,3 vaut de 0,285 à 0,446 selon le pli, et de 0,331 à 0,382 quand on retire successivement chaque ville. En revanche, l'indice des résidus continus devient −0,038 au pli 3. Le signe de l'erreur a une association bien moindre que son amplitude. Une meilleure description des dépendances ne se traduira donc pas nécessairement par une meilleure médiane.

**Contrôle par paires orientées.** Parmi 552 orientations dont la première remise vaut 0,3, l'autre vaut 0,3 dans 52,9 % des cas. Parmi 2 108 orientations dont la première dépasse 0,3, la proportion tombe à 10,5 %. La fréquence du zéro reste proche, 6,9 % et 6,4 %. Après pondération des 29 strates communes de ville, ancienneté et disponibilité km de l'autre annonce par leurs effectifs minimaux, l'écart sur 0,3 reste de +37,46 points contre +0,44 pour le zéro. L'écart de résidu moyen est −2,04 et négatif dans les cinq plis. Les réponses de la même validation ne servent ici qu'au constat statistique. Elles seraient interdites en prédiction.

[Distances et sensibilités](espace.csv) · [Placebo](placebo.csv) · [Paires orientées](canaux.csv) · [Contrastes](contrastes.csv)

**Interprétation.** L'hypothèse économique d'un marché du véhicule localement plus cher n'est pas suffisante pour expliquer ces indices. Dans cet échantillon les prix bruts centrés se ressemblent peu entre annonces proches, alors que la concession minimale se concentre fortement. Des pratiques, une composition non mesurée ou une règle statistique commune sont compatibles. Aucune origine n'est identifiée. L'observation de Y > 0,3 est une sélection après coup, réservée au diagnostic.

## 4. Le prix comme position sur un marché

Les caractéristiques du véhicule sont partiellement imbriquées. Les versions exactes sont rares, l'année et les km covarient et les absences de km ont une répartition différente selon l'année. Une référence par groupe très fin s'effondre faute de support. Une référence large rapproche des configurations différentes. Le choix entre les deux modifie l'interprétation d'un prix élevé.

**Diagnostic sans ajustement.** Comparer des négociables de même marque, modèle, année, carburant, cylindrée normalisée et type de vendeur, dans des villes différentes. Orienter les paires du prix le plus élevé vers le plus bas. Les prix identiques sont écartés. Reprise des seuils de distance historique en log-prix, avec séparation des régimes de km.

| Groupe | Paires | Y plus élevé sur l'annonce la plus chère | Différence moyenne de remise | Différence prévue S11 |
|---|---:|---:|---:|---:|
| Km à ≤ 30 000 d'écart, ΔlogP < 0,10 | 299 | 49,5 % | +0,53 | +0,54 |
| Km à ≤ 30 000 d'écart, ΔlogP > 0,22 | 91 | **79,1 %** | **+5,44** | +3,38 |
| Km à > 30 000 d'écart, ΔlogP > 0,22 | 106 | 60,4 % | +1,36 | +0,70 |
| Un seul km absent, ΔlogP > 0,22 | 108 | 49,1 % | +1,07 | +1,82 |

ΔlogP > 0,22 représente un prix supérieur d'environ 24,6 % ou plus. Les 91 paires concernent 157 annonces et 50 modèles. Le taux de zéro vaut 4,4 % côté cher contre 29,7 % côté bas. Il y a des ex æquo sur la remise. Les comparaisons interplis permettent qu'une annonce ait participé à l'apprentissage de la prédiction de l'autre. En imposant le même pli, il ne reste que 15 paires strictes au grand écart et km proches. Avec le groupe plus large marque–modèle–année, le déficit moyen S11 sur ces grands écarts passe de 1,24 à 0,36 point en restreignant aux 31 paires de même pli. **L'association de prix est crédible, sa sous-exploitation est moins certaine.** Ni le montant ni la direction d'une correction ne sont établis.

Le contrôle individuel calcule le rang relatif (nombre de prix strictement inférieurs + moitié des égaux) / effectif du groupe technique, sur les seules références du train externe, tous statuts confondus. Avec au moins deux références strictes, 1 173/3 794 négociables disposent d'un rang, et 887/2 264 au test avec tout le train. Aux rangs ≤ 0,25, médiane réelle 1,85 contre 3,07 prévue sur 370 lignes. Aux rangs ≥ 0,75, 5,90 contre 5,31 sur 375 lignes. Les médianes des résidus valent respectivement 0 et +0,28. Une différence de médianes ne mesure pas le décalage optimal. Les signes du groupe supérieur ne sont pas stables sur les cinq plis. À trois références strictes, la couverture de développement tombe à 659 lignes.

Ces contrôles motivent une représentation probabiliste à support partagé, plutôt qu'une règle d'intervention sur quelques paires. [Paires](paires.csv) · [Rangs et stabilité](rangs.csv)

## 5. Ce que la validation permet de conclure

Le [diagnostic P39](../campagne_p39_validation/SYNTHESE.md) montre que 1 175/1 176 annonces professionnelles test ont un vendeur déjà connu, contre aucun particulier. Les plis mélangés sont raisonnables pour cette structure. Le groupement par vendeur teste une situation plus difficile. Il ne répond pas à la dépendance des cibles entre annonces géographiquement proches.

J'ai comparé le support géographique à effectif d'apprentissage égal, uniquement avec les coordonnées et le statut négociable. Sans identifiants, c'est un plafond de couverture avant exclusion du vendeur. Les 11 320 comparaisons du test à 4 000 références représentent cinq lectures des mêmes 2 264 annonces.

| Requête | ≥ 1 voisin à moins de 0,01° | ≥ 20 à moins de 0,04° | Distance médiane au 20e |
|---|---:|---:|---:|
| Validation sur 4 000 | 93,67 % | 95,31 % | 0,0161° |
| Test sur 4 000 | 94,13 % | 95,57 % | 0,0160° |
| Test sur 5 000 | 95,41 % | 96,64 % | 0,0143° |

[Couverture par ville](couverture.csv)

Le test ressemble à une tâche d'interpolation locale sur cet indicateur. Cela ne démontre ni une partition aléatoire du concours ni une représentativité parfaite de sa fraction publique. Un découpage géographique bloqué répond à une question complémentaire de transfert. Il ne doit pas devenir l'unique critère de sélection.

**Limites importantes.** Les plis 220319 ont guidé la sélection des modèles et cet audit. La répétition de résultats sur ces cinq plis ne crée pas de données nouvelles. Les intervalles historiques par vendeur ne capturent pas un choc partagé entre vendeurs d'une même zone. Les archives de confirmation antérieures ne sont plus des observations vierges au sens scientifique. Aucun fichier de pli ou d'OOF de confirmation n'a été ouvert pour P68. Les bilans historiques suffisent à la chronologie. Ne pas rouvrir ces découpages pour sélectionner une hypothèse.

## 6. Lecture critique des campagnes P0–P67

Le parcours ci-dessous distingue les tests effectués, les diagnostics et les numéros sans trace exploitable. Sources de départ [transmission historique](../transmission_astra_20261215/SYNTHESE.md), [audit P27](../campagne_p27_audit_astra/RAPPORT.md) et bilans des dossiers de campagne. Les scores sont comparés uniquement aux témoins du même découpage.

| Période | Résultat et portée |
|---|---|
| P0–P3 | Reproduction et imbrication de la correction, normalisation des unités puis prix net auxiliaire. La remise déduite directement du prix net échoue. La confirmation historique de decote_net gagne 0,08758 sur la référence stricte. Une représentation de prix apporte un gain, sans identifier une valeur intrinsèque. |
| P4–P8 | Scénarios de km, texte de version, diagnostic des grosses erreurs, dispersion vendeur, densité, géographie agrégée, QRF et rapport économique. Les écrans courts n'écartent pas toutes les structures. La redécouverte géographique ultérieure contredit une lecture définitive de P7. |
| P9–P12 | Exposant de la cible auxiliaire, rang 2, posterior de km, mélanges. Le bénéfice individuel du rang est faible. La complémentarité des erreurs porte S7. Un signal sérieux de prix ne garantit pas la pertinence du mécanisme de négociation proposé. |
| P13–P19 | Co-apprentissage P13-bis inférieur sur un pli, régimes logistiques P14, abstention totale P15, audit P16, entretien P17, paires P18 et décote de km manquant P19. P18 ne pouvait modifier que 136 lignes. Le remplacement des fonctions de C dans P19 persiste sur les B suivants dans le code archivé, donc B seul est mal isolé. |
| P20–P22 | Décomposition, correction, noyau Nyström et diversification puis S8. P22 sépare zéro, 0,3 et quantiles et perd seul, mais diversifie S8. Son rôle dans S11 est partiel. |
| P23–P27 | Valorisation hiérarchique, incertitude, boosting lissé, capacité et alpha n'établissent pas de rupture. P26 adaptatif vaut 3,09403, la composition effective S9 vaut 3,09992. P27 distingue ces deux objets et localise un défaut de couverture. |
| [P28](../campagne_p28/BILAN.md)–P32 | Calibration incomplète après un pli. Censure globale P29 et inversion prix–remise P30 perdent contre S9. P31 ne dégage pas de mélange décisif. P32 n'établit pas de supériorité des catégories natives. |
| P33–P38 | Diagnostics techniques P33. [Résultats P34](../campagne_p34/results.json) disponibles sans bilan final identifié, variante technique 3,09410 contre 3,09992. P35 ouvre courbes partagées et seuils. P36 et P37 perdent. P38 obtient au mieux 3,49061 en direct. La représentation du marché compte davantage que la marque d'algorithme dans ces essais. |
| P39–P42 | Validation, réexamen des opportunités, vendeur et franchissements. P42 ne bat pas S9, S10 à 3,08722 sur le public. Les seuils globaux testés ne modélisaient pas un champ spatial partagé entre plusieurs mécanismes. |
| P43–P46 | Découverte, contrôle, choix du voisinage et confirmation documentée de S11. P45 atteint 2,99084 contre 3,00554 pour la première géographie. La rupture provient surtout du passage de S9 à la géographie. |
| P47–P51 | Restreindre le voisinage par similarité économique dégrade. Zones radiales et densité gagnent moins de 0,004. Temps peu concluant. Fragments de version sans transfert à la MAE. P51 établit la dépendance spatiale résiduelle. |
| P52–P56 | Aucune campagne autonome retrouvée pour P52 ou P56. P53 lisse des résidus imbriqués, gain 0,00216. [P54](../campagne_p54/PROTOCOLE.md) transporte le rang de S11 entre distributions empiriques de ville et de voisinage et perd 0,02077. Restreindre P54 aux 492 anciens sans km en P55 donne 2,98010 au global, gain incertain. |
| P57–P62 | Le signe est partiellement prévisible, mais son exploitation en P58 ne gagne que 0,00760 en aléatoire, IC corrigé incluant zéro. Pas de trace autonome P59. P60 arrêté avant mesure du snapping, P61 sans correspondance stricte, P62 sans frontière économique stable. Une absence de test n'est pas une réfutation. |
| P63–P67 | Architectures proposées, pilote FT-Transformer P63-A à 4,08366 contre 3,20976 sur un pli. Diversification P64 négative au pilote. P65 top 50 global, P66 exceptions fermes sans seuil suffisamment soutenu, P67 structure des CSV. Aucun de ces diagnostics n'établit une borne irréductible. |

Les deux expériences proposées dans [PROPOSITIONS.md](PROPOSITIONS.md) n'apparaissent pas sous cette forme dans les archives consultées. L'absence de dossiers P52, P56 et P59 limite toute affirmation d'inédit absolu.

## 7. Reproduction et limites de l'audit

Depuis la racine, la commande `.\.venv-windows\Scripts\python.exe -B -X utf8 research/campagne_p68/audit.py` régénère uniquement les tableaux P68 et les [contrôles](controles.json). Le script utilise les colonnes officielles hors identifiants et nombre de messages, les OOF P45 et P22 de développement et les empreintes. Il ne charge aucun estimateur. Les prix inférieurs à 1 000 sont multipliés par 1 000 et les cylindrées supérieures à 10 divisées par 1 000, selon la convention historique. Ces transformations ne modifient pas les CSV originaux.

Dans les tableaux, « old » comme effectif compte les années ≤ 2011, « old_flag » est le groupe correspondant. « high » compte les remises ≥ 15, « common » les résidus S8, P22 et S11 strictement du même signe. Les contributions ont 5 000 pour dénominateur. Les lignes des différents découpages de [segments.csv](segments.csv) se recouvrent. Les comparaisons sont exploratoires. Les valeurs manquantes de carburant sont exclues des paires strictes lorsque la clé de regroupement est absente. Aucun accès externe, aucune consultation de solution concurrente, aucun ajustement de prédicteur, aucune modification de référence, aucune soumission et aucune opération Git.
