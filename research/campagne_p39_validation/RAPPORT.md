# P39 · Que mesure réellement notre validation ?

NHXDS · 16 décembre 2026 · Audit sans entraînement

## Verdict

**Conserver le KFold mélangé comme validation de développement et S9 comme référence.** Le découpage 220319 reproduit bien la coexistence de professionnels déjà connus et de particuliers nouveaux. À taille de référence égale, les différences de couverture des véhicules sont faibles. Le défaut principal est la réutilisation des mêmes plis pour choisir des idées, des paramètres et des poids. La précision des petits gains est donc moins bonne que ne le suggèrent les seuls intervalles publiés.

**Les différences observables entre train et test ne suffisent pas à remettre en cause le rejet de P37 et P38 face à S9.** Dans 19 scénarios descriptifs de composition, le meilleur SVR reste derrière S9 de 0,383 à 0,395 point, le meilleur CatBoost de 0,387 à 0,398. Ces scénarios ne couvrent pas une éventuelle modification de la relation entre annonces et remises. Ils ne fournissent aucune estimation vérifiable du score privé.

**La décision est plus fragile pour les écarts de quelques centièmes.** La même recette S8 varie de 0,03085 entre deux découpages historiques. À plis communs, S9 bat S8 sur les cinq blocs avec un gain de 0,02267. Un seuil de rejet automatique à 0,03 aurait écarté cette amélioration. Les [deux actions et le protocole de confirmation](PLAN.md) sont proposés, sans lancement.

## 1. Périmètre et méthode

Les comparaisons de populations utilisent uniquement [train.csv](../../data/train.csv) et [test.csv](../../data/test.csv). Les calculs de pertes utilisent uniquement les vraies remises du train et des prédictions hors pli déjà archivées. Aucun modèle, aucune prédiction par ligne pour le test, aucune recherche de la composition du leaderboard. La colonne de messages est exclue dès la lecture, avant les contrôles des valeurs manquantes. L'identifiant d'annonce sert à l'alignement. Les partitions réservées n'ont été ni générées ni lues.

Le [kit officiel](../../README.md) indique la cible en pourcentage du prix demandé et la MAE. Il renvoie à Kaggle pour le règlement et le dictionnaire complets. Faute de copie exhaustive disponible localement et sans accès Internet, on ne peut certifier la procédure d'échantillonnage, les définitions métier détaillées, la disponibilité temporelle de chaque attribut, ni les clauses absentes. L'année d'immatriculation ne date pas la publication. Le mois isolé ne permet pas d'établir un découpage chronologique.

Le [script reproductible](audit.py) contrôle l'empreinte du train, les tailles, les identifiants et l'alignement des archives disponibles. [Résultats et empreintes](diagnostic.json). Une différence de MAE est exprimée en points de remise. Les écarts de fréquence sont en points de pourcentage. Ancien désigne 2011 ou avant, suivant les travaux historiques. Chaque observation pèse autant dans le score officiel, même si son vendeur publie souvent.

## 2. Train et test, mêmes populations observables ?

### Structure générale

| Mesure | Train | Test |
|---|---:|---:|
| Annonces | 5 000 | 3 000 |
| Professionnels | 2 043 · 40,86 % | 1 176 · 39,20 % |
| Identifiants professionnels distincts | 129 | 130 |
| Particuliers, tous uniques dans leur fichier | 2 957 | 1 824 |
| Prix fermes | 1 206 · 24,12 % | 736 · 24,53 % |
| Prix négociables | 3 794 · 75,88 % | 2 264 · 75,47 % |
| Véhicules anciens | 1 906 · 38,12 % | 1 077 · 35,90 % |
| Anciens négociables sans km | 492 · 9,84 % | 289 · 9,63 % |
| Kilométrage déclaré nul | 184 | 103 |
| Prix corrigé, médiane en MAD | 109 750 | 112 000 |
| Prix corrigé, premier et troisième quartiles | 58 500 à 197 000 | 59 500 à 199 000 |
| Prix corrigé, 90e percentile | 331 550 | 349 000 |
| Cylindrée corrigée, médiane | 1,8 | 1,8 |
| Puissance fiscale, médiane | 10 | 10 |
| Nombre moyen d'options | 6,37 | 6,39 |

Aucun doublon exact parmi les champs communs autorisés hors identifiant, dans les fichiers ou entre eux. Une clé plus lâche marque–modèle–année–km–prix corrigé est déjà présente pour 0,30 % du test contre 0,24 % en validation. Une coïncidence ne prouve pas qu'il s'agisse du même véhicule. L'absence de doublon exact ne garantit pas l'indépendance.

**Marques et années.** Le train comprend 54 marques et 488 noms de modèle distincts, le test 47 et 463. Volkswagen passe de 322/5 000 à 229/3 000, soit +1,19 point. Citroen passe de 200 à 86, soit −1,13 point. Le couple BMW–X5 passe de 76 à 27, soit −0,62 point. L'année 2015 passe de 12,22 à 13,20 %. Les trois annonces de 1995 du train n'ont pas d'équivalent de cette année dans le test. Une seule annonce test présente une marque inédite, 81 un couple marque–modèle inédit. Les tableaux exhaustifs des marques et des années sont dans le JSON.

**Unités.** Le prix brut présente un saut de 739,5 à 6 500 dans le train et de 823 à 6 000 dans le test. La convention P1 multiplie par 1 000 les 63 et 34 prix sous 1 000. Les cylindrées sautent de 6,8 à 900 et de 6 à 1 000. La division par 1 000 au-dessus de 10 concerne 229 et 118 lignes. Ce sont des hypothèses de format étayées par les valeurs. Dans chacun des fichiers, 23 vendeurs utilisent le grand format de cylindrée. Aucun identifiant ne mélange les deux formats, même sur l'union des CSV. **Le format est lié au vendeur.** Un GroupKFold change également la distribution de cette convention de saisie. Les proportions par pli vont de 2,2 à 7,9 % en GroupKFold, de 3,9 à 5,3 % sur 220319 et de 4,4 à 4,8 % en hybride.

### Valeurs manquantes

| Champ | Train | Test | Écart test − train |
|---|---:|---:|---:|
| Entretien | 34,36 % | 35,53 % | +1,17 |
| Version | 33,36 % | 34,93 % | +1,57 |
| Couleur | 20,94 % | 23,47 % | +2,53 |
| Kilométrage | 16,32 % | 15,40 % | −0,92 |
| Portes | 11,82 % | 11,37 % | −0,45 |
| Places | 11,76 % | 12,50 % | +0,74 |
| Carrosserie | 10,10 % | 10,13 % | +0,03 |
| Carburant | 0,16 % | 0,20 % | +0,04 |
| Boîte | 0 % | 0,07 % | +0,07 |

Aucune autre absence parmi les champs étudiés. Les deux boîtes manquantes du test exigent un encodage qui accepte une absence non vue. **Le recul global du kilométrage manquant masque deux mouvements opposés.** Chez les particuliers, la fréquence passe de 17,04 à 14,97 %. Chez les professionnels, elle monte de 15,27 à 16,07 %. Les prix fermes augmentent chez les particuliers de 20,22 à 21,55 % et diminuent chez les professionnels de 29,76 à 29,17 %. Le poids des particuliers négociables récents à km renseigné passe de 27,28 à 29,33 %. Les groupes ne se déplacent pas tous dans le même sens.

### Distinguer changement de composition et rareté

Pour une clé catégorielle, la distance de variation totale vaut la moitié de la somme des écarts absolus de fréquences. Elle augmente mécaniquement avec le nombre de modalités rares. Pour la situer, le script redistribue aléatoirement 499 fois les **covariables seules** en deux groupes de mêmes tailles. Pour les identifiants professionnels, les tailles sont 2 043 et 1 176. Chaque ligne du tableau compare la distance réelle à une référence descriptive sans modèle.

| Clé | Distance observée | Médiane aléatoire | 95e percentile aléatoire |
|---|---:|---:|---:|
| Marque | 0,0645 | 0,0530 | 0,0649 |
| Marque et modèle | 0,1913 | 0,1839 | 0,1954 |
| Marque, modèle et année | 0,4632 | 0,4561 | 0,4658 |
| Année | 0,0312 | 0,0363 | 0,0496 |
| Identifiants professionnels, pondérés par annonce | 0,1625 | 0,1461 | 0,1645 |
| Tranche de prix | 0,0076 | 0,0173 | 0,0310 |
| Carburant, boîte et tranche de cylindrée | 0,0347 | 0,0353 | 0,0467 |
| Motif des neuf valeurs manquantes | 0,0662 | 0,0660 | 0,0775 |
| Type vendeur, ferme, ancien, km absent | 0,0415 | 0,0299 | 0,0424 |
| Cohorte et tranche de km | 0,0311 | 0,0352 | 0,0485 |
| Cohorte et tranche de prix | 0,0299 | 0,0341 | 0,0467 |
| Type, ferme, photos et entretien | 0,0527 | 0,0488 | 0,0599 |
| **Origine** | **0,0295** | **0,0092** | **0,0219** |

La distance élevée des triplets techniques est proche de celle obtenue par simple rareté. Les marques et la composition des professionnels sont dans le haut de leur référence. L'origine est la seule des 26 distances examinées qui dépasse son 95e percentile. « WW au Maroc » passe de 70,72 à 73,67 %, « Dédouanée » de 20,60 à 18,63 %, « Importée neuve » de 8,68 à 7,70 %. Avec la seule composition test par cohorte et prix, la part « WW au Maroc » attendue à fréquences conditionnelles train fixes serait de 70,78 %. Cette différence mérite d'être consignée, mais son effet isolé sur la MAE standardisée est de −0,00150.

Les redistributions sont un repère sous échangeabilité des annonces, hypothèse discutable pour les professionnels répétés. Les 26 diagnostics sont dépendants, sans correction de multiplicité. Un dépassement isolé ne démontre pas un changement de mécanisme. Le plus grand écart moyen standardisé des variables numériques brutes vaut 0,062 pour Bluetooth. Cette faible amplitude ne garantit pas une même relation entre X et Y.

## 3. Les découpages vus depuis une annonce de validation

Les indices des quatre protocoles P2 ont été reconstitués et confrontés aux 20 blocs [decote_net archivés](../campagne_01/). Le [KFold et le GroupKFold historiques](../../kit/research_four_hypotheses.py) utilisent cinq plis. Le GroupKFold n'est pas mélangé, son étiquette 2026 ne tire pas de partition aléatoire. L'[hybride 613](../campagne_01/validation.py) répartit d'abord chaque vendeur répété entre les plis, puis les autres lignes par type. Le développement 220319 utilise KFold mélangé, cinq validations de 1 000. Chaque annonce est comparée aux lignes réellement disponibles dans l'apprentissage correspondant.

| Découpage | Pro déjà connu | Particulier connu | Pro avec ≥ 10 références vendeur | Marque-modèle ≥ 5 | Triplet année connu | Triplet ≥ 5 | Version connue si présente |
|---|---:|---:|---:|---:|---:|---:|---:|
| KFold 42 | 99,90 % | 0 % | 68,09 % | 84,62 % | 76,96 % | 14,54 % | 15,91 % |
| KFold 2025 | 99,90 % | 0 % | 67,79 % | 84,66 % | 77,62 % | 14,88 % | 16,78 % |
| GroupKFold vendeur | 0 % | 0 % | 0 % | 84,98 % | 77,04 % | 14,06 % | 16,63 % |
| Hybride 613 | 100 % | 0 % | 70,58 % | 85,06 % | 77,72 % | 14,52 % | 16,03 % |
| **KFold 220319** | **100 %** | **0 %** | **69,21 %** | **84,80 %** | **77,64 %** | **14,84 %** | **17,32 %** |
| Test face aux cinq trains de 4 000, moyenne | 99,91 % | 0 % | 66,89 % | 83,65 % | 76,85 % | 16,02 % | 18,09 % |
| Test face aux 5 000 | 99,91 % | 0 % | 73,81 % | 87,80 % | 81,43 % | 22,17 % | 21,57 % |

**Constat principal.** Pour le triplet marque–modèle–année, la différence test complet moins validation est de +3,79 points. À référence égale de 4 000, elle vaut −0,79 point. L'ajout des 1 000 références augmente la couverture test de 4,58 points. Pour les triplets à cinq exemples ou plus, l'écart de +7,33 points se réduit à +1,18. Cela mesure une différence d'information disponible, sans mesurer le gain d'un réentraînement sur 5 000.

- **KFold mélangé.** Adapté à la présence des vendeurs observée. Les 2 957 particuliers sont tous uniques et aucun des 1 824 particuliers test n'est connu. Chez les professionnels test, 1 175 lignes sur 1 176 ont un vendeur déjà vu. Le chevauchement vendeur correspond au problème observable. Il ne dispense pas de grouper l'incertitude.
- **GroupKFold.** Bon test de résistance à de nouveaux professionnels. Il retire un signal réellement disponible et modifie aussi les apprentissages internes de P2. Il répond à une autre question et n'est pas nécessairement plus pessimiste sur chaque pli.
- **Hybride.** Réduit la variabilité du taux de professionnels à 40,8–40,9 %. La distance moyenne des 16 cellules au test vaut 0,0499 contre 0,0519 sur 220319. Sa distance moyenne de marque vaut 0,0938 contre 0,0853. Il ne domine donc pas le KFold. Il impose aussi une présence régulière des vendeurs qui n'est pas garantie par le règlement disponible.

La composition marginale des 5 000 validations réunies est identique pour tous les découpages complets. Comparer seulement cette composition ne permet pas de départager les protocoles. Les différences pertinentes se trouvent dans la couverture par l'apprentissage, la variabilité entre plis et les performances appariées.

**Exemple du nombre de comparables.** Les 1 118 lignes sans référence du même triplet marque–modèle–année ont une MAE S9 de 3,517 contre 3,006 pour les 3 140 lignes avec une à quatre références et 2,835 pour les 663 lignes qui en ont cinq à neuf. La MAE remonte à 3,161 pour les 79 lignes avec dix à dix-neuf références. Le type de véhicule change avec la fréquence des annonces. Ces quatre groupes ne mesurent donc pas l'effet causal d'ajouter un comparable au train.

### Les cinq plis actuels

| Pli | Pro | Anciens | Sans km | Fermes | Anciens négociables sans km | MAE S9 | MAE S9 aux poids test des 16 cellules |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40,1 % | 40,4 % | 16,3 % | 24,7 % | 96 | 3,28718 | 3,2593 |
| 2 | 40,7 % | 40,3 % | 16,5 % | 25,1 % | 96 | 3,09799 | 3,0560 |
| 3 | 42,1 % | 36,6 % | 16,5 % | 23,4 % | 96 | 3,00843 | 3,0222 |
| 4 | 41,3 % | 35,0 % | 15,1 % | 24,6 % | 92 | 2,94090 | 2,9533 |
| 5 | 40,1 % | 38,3 % | 17,2 % | 22,8 % | 112 | 3,16510 | 3,0601 |

L'amplitude brute est 0,34628. Après standardisation séparée de chaque pli elle reste proche de 0,306. Le cinquième pli est particulièrement sensible à la composition. Le premier demeure difficile. Les petites cellules et les variations de modèles ajustés empêchent d'attribuer tout l'écart à une cause unique. Aucun pli n'a été retiré.

## 4. La composition suffit-elle à renverser les décisions ?

On conserve les erreurs absolues hors pli déjà observées. Pour une partition en cellules g, la MAE standardisée est la somme de la fréquence test de g multipliée par la MAE OOF train dans g. Cette analyse suppose la perte conditionnelle stable dans chaque cellule. Les poids s'appliquent aux annonces, jamais aux prédictions. Les différents scénarios ne s'additionnent pas et ne sont pas choisis d'après le score public.

| Pondération | S9 | SVR C P37 | CatBoost complet Z P38 | Avance S9 sur S8 |
|---|---:|---:|---:|---:|
| OOF originale | 3,09992 | 3,48912 | 3,49061 | 0,02267 |
| Type vendeur seul | 3,11650 | 3,50689 | 3,50917 | 0,02296 |
| Ancien seul | 3,05216 | 3,43936 | 3,44083 | 0,02247 |
| Origine seule | 3,09842 | 3,48428 | 3,48599 | 0,02317 |
| Type, ferme, ancien, km absent | 3,07146 | 3,45836 | 3,46141 | 0,02122 |
| Type et ville | 3,12250 | 3,51099 | 3,51266 | 0,02330 |
| Cohorte et tranche de prix | 3,04481 | 3,43405 | 3,43670 | 0,02309 |
| Nombre de références du triplet | 3,07822 | 3,46222 | 3,46573 | 0,02334 |

Le test contient moins de véhicules anciens, ce qui tire le score standardisé vers le bas, mais aussi moins de professionnels, ce qui le tire vers le haut. Le score absolu est plus sensible à la composition que l'écart entre les modèles. Le scénario à 16 cellules garde au minimum 17 observations par cellule train et un poids individuel maximal de 1,86 fois le poids uniforme. Certains autres scénarios descendent à une ou deux observations. Leurs extrêmes servent uniquement à apprécier la sensibilité.

Sur les 19 scénarios, l'avantage de S9 sur S8 se situe entre 0,02122 et 0,02500. P31 masse garde un avantage descriptif sur S9 de 0,00636 à 0,01082. Cela ne règle pas l'incertitude de cet avantage. L'écart de 0,08487 entre 3,09992 local et 3,01505 public n'est pas un biais calibrable. On ignore la composition et les cibles effectivement évaluées en public. Les effets de taille d'apprentissage, d'échantillonnage et de sélection restent confondus.

**Où se joue l'écart avec les modèles directs ?** Sur les 3 160 négociables à km connus, S9 vaut 2,9193, le SVR 3,4595 et CatBoost 3,4788. Ce seul groupe contribue respectivement 0,3414 et 0,3536 aux retards globaux de 0,3892 et 0,3907. Les fermes expliquent 0,00172 dans les deux cas. Les 492 anciens négociables sans km expliquent 0,0412 et 0,0332. La différence est largement portée par les annonces ordinaires avec kilométrage. Changer la place des seuls cas difficiles ne règle pas le problème.

Les 19 scénarios comprennent sept répartitions simples (origine, cohorte, type vendeur, ancien, ferme, km absent, tranche de prix), sept croisements (les 16 cellules, leur variante à quatre cohortes, cohorte × km, cohorte × prix, type × ville, contexte commercial, origine × cohorte × type), trois distributions de nombres de références (vendeur, marque-modèle, triplet), ainsi que le nombre de références du triplet croisé avec type et statut ferme, et les 16 cellules croisées avec l'origine. Les scénarios de nombres de références emploient les autres plis pour les lignes train et le train complet pour les lignes test. Ils changent la fréquence des niveaux de couverture dans l'analyse, sans améliorer les prédictions déjà calculées.

## 5. Contrôle des méthodes et des archives

### Chemins d'apprentissage

**S8 et S9.** Lecture de [S8](../submission8/prepare.py), [P22](../campagne_p22/run.py), [S9](../submission9/prepare.py), [Ridge](../campagne_01/decote.py), [prix](../../kit/research_four_hypotheses.py) et [préparation interne](../../kit/research_missingness_local_20261213.py). Les requêtes externes sont masquées. Les auxiliaires utilisant la remise pour reconstruire le prix net apprennent sur les sous-trains. Le correcteur reconstruit les variables dans ses trois sous-plis. Le prix de groupe dans [research_features](../../kit/research_features.py) exclut la ligne si plusieurs exemples existent. Le repli global inclut le prix connu de la ligne, sans sa remise. Les catégories et les imputations sont apprises côté train. Aucun usage de la cible externe ni des messages identifié sur les chemins S9 inspectés. Une inspection de code et de sorties ne remplace pas une preuve dynamique de tous les états historiques.

Les lignes d'apprentissage portent une estimation auxiliaire hors sous-pli, les validations une moyenne d'estimations. Le correcteur est construit sur des sous-trains négociables plus petits. Les dispersions peuvent changer. Les anciennes corrections P0 réutilisaient des variables construites avant le découpage interne. Il faut distinguer cette dépendance interne d'une fuite vers la validation externe. La branche stricte les reconstruit.

**P37 et P38.** Contrôle des [SVR](../campagne_p37_simplicite/run.py), des [arbres](../campagne_p38/run.py), des indices, identifiants, cibles, prédictions de chacun des cinq blocs et de leur concaténation. Les validations externes sont masquées. Les références de log-prix par année puis marque-modèle sont recalculées dans chaque train, y compris pour la sélection interne. Les prédictions fermes valent zéro. Aucun Z global n'est injecté dans les validations internes.

Trois nuances changent l'interprétation des ablations.

1. Pour Z, le seuil de cinq références marque-modèle est atteint sur 79,43 % des lignes internes d'apprentissage externe, 84,80 % des validations et 87,80 % du test face aux 5 000. Pour une même annonce test, le passage de 4 000 à 5 000 références change en moyenne le régime de repli dans 4,15 % des cas. Ce changement ne correspond pas à un gain mesuré.
2. Dans P37, A et B ont sélectionné le même paramètre C sur quatre plis, mais 3 et 1 sur le quatrième. Leur différence compare donc deux procédures réglées séparément. Dans P38, le réglage est fait sur le complet avec Z, puis partagé. Les trois familles sélectionnent le maximum proposé sur cinq plis, 300, 400 et 400 itérations. Z améliore les six comparaisons sur chacun des cinq plis à capacité commune, sans démontrer le plafond de chaque famille optimisée indépendamment.
3. P38 conserve les 200 modalités les plus fréquentes ayant au moins deux exemples dans le train négociable. Sur les 2 499 négociables à version renseignée, 13,93 % retrouvent leur libellé dans ce train, mais **1,48 %, soit 37 lignes**, gardent une catégorie distincte. Pour le modèle, ces taux sont 96,89 et 79,65 %. Le terme « complet » décrit les colonnes présentées. Il ne garantit pas que leur information détaillée ait été testée. P34 a déjà traité certains marqueurs de version, avec un gain limité.

### Comparabilité et corrections passées

| Cas | Vérification et portée |
|---|---|
| [P2](../campagne_01/RAPPORT.md) | Même famille decote_net, MAE recalculées de 3,17086 sur 42, 3,19737 sur 2025, 3,17557 en hybride et 3,19946 par vendeur. Les graines internes et l'organisation des sous-plis changent aussi. Aucune de ces valeurs n'est celle de S9. |
| [P20-A](../campagne_p20/CORRECTIONS_METHODOLOGIQUES.md) et [P21](../campagne_p21/BILAN_P21_A_PHASE1.md) | Étiquettes de plis initialement concaténées dans le mauvais ordre, correction documentée. Les indices P21 archivés concordent avec 170319. S8 passe de 3,15345 à 3,12259 sur 220319. La différence absolue moyenne des deux sorties atteint 1,053 sur les négociables. Même recette, ensembles d'apprentissage différents. |
| [P25](../campagne_p25/BILAN.md) et [P25-bis](../campagne_p25bis/BILAN.md) | La sélection interne utilise une approximation moins coûteuse, la branche principale sans correction. Les quatre alpha fixes n'ont pas été comparés sur cinq plis par la recette entière. L'absence de promotion ne réfute donc pas tous les réglages. |
| [P26](../campagne_p26/BILAN.md) et [manifeste S9](../submission9/manifest.json) | Les alpha externes valent 15, 5, 0,5, 1,5 et 1,5. La procédure adaptative vaut 3,09403. Au réentraînement complet, alpha 1,5 reproduit S8 à 3,56 × 10⁻¹⁵ près selon le manifeste. L'OOF de S9 fixe, 75 % S8 et 25 % P22 partagé, vaut 3,09992. Les deux identités OOF sont vérifiées séparément. |
| [P28](../campagne_p28/BILAN.md) | La calibration modifiait les fermes à tort. Résultats corrigés sur un seul pli, 3,27427 contre 3,28718. L'essai s'est arrêté au plafond de coût. Il est incomplet, sans preuve de réussite ni de rejet. |
| [P36](../campagne_p36/CORRECTIONS.md) | Premier passage invalide sur toutes les lignes. La version corrigée respecte les négociables et conserve S9 sur les fermes. MAE 3,38950 pour le modèle complet corrigé. Aucune raison de réhabiliter le premier passage. |
| [P38](../campagne_p38/BILAN.md) | Le pilote initial parcourait des catégories absentes de la base réduite. La correction limite l'encodage aux colonnes présentes. Le pilote réutilisé portait sur le complet, où toutes ces colonnes étaient présentes. Les archives vérifiées ne montrent pas d'inversion train/validation. |

Un autre défaut réel concerne trois interactions anciennes de [research_features.py](../../kit/research_features.py), fondées sur la valeur inexistante « professional » au lieu de « dealer ». Elles valent toujours zéro lorsqu'elles sont activées. Le chemin S8 inspecté active la famille age_price, P22 utilise dealer explicitement, et [d'autres essais](../../kit/research_four_hypotheses.py) testaient déjà dealer. Il serait excessif d'en déduire que l'information vendeur n'a jamais été testée.

## 6. Quelles conclusions historiques résistent ?

**Les résultats P37/P38 écartent des configurations précises.** Les pertes face à S9 sont présentes dans chacun des cinq plis. Retirer un pli à tour de rôle laisse un retard de 0,377 à 0,406 pour le SVR, 0,370 à 0,411 pour CatBoost. En revanche, le SVR devance CatBoost de 0,00150 seulement, en gagnant un seul pli. Sans un pli, son gain varie de −0,01570 à +0,01289. Aucun classement fiable entre ces deux candidats. Le score autour de 3,49 n'est pas une limite intrinsèque des modèles directs.

**Les petits gains sont une autre question.** Pour chaque ligne on soustrait l'erreur absolue du candidat à celle du témoin. Les erreurs types ci-dessous utilisent les sommes de différences centrées par grappe, divisées par le nombre total de lignes, avec correction G/(G−1) sur la variance pour G grappes. Les regroupements sont alternatifs et les prédictions restent figées.

| Comparaison, gain positif favorable au second | Gain | Plis gagnés | Erreur type vendeur | Erreur type marque-modèle | Gain après retrait d'un pli |
|---|---:|---:|---:|---:|---:|
| S8 → S9 fixe | +0,02267 | 5/5 | 0,00764 | 0,00775 | +0,01501 à +0,02797 |
| S9 → P31 masse | +0,00844 | 3/5 | 0,00709 | 0,00753 | +0,00038 à +0,01249 |
| S9 → P37 C | −0,38920 | 0/5 | 0,02778 | 0,02940 | −0,40564 à −0,37722 |
| S9 → P38 CatBoost complet Z | −0,39069 | 0/5 | 0,03039 | 0,03215 | −0,41077 à −0,36982 |

Pour P31, le premier pli apporte +0,04065 à lui seul sur ses 1 000 lignes. Sans lui le gain global tombe à +0,00038. L'[intervalle historique corrigé](../campagne_p31/BILAN.md) va de −0,01146 à +0,02833. La piste demeure incertaine. Pour S9 contre S8, le gain reste positif après retrait de n'importe quel vendeur ou couple marque-modèle, minima +0,02018 et +0,01990. Ces retraits enlèvent les pertes, sans réentraîner les modèles.

**Surapprentissage du processus.** Les cinq validations ne sont pas cinq échantillons indépendants. Deux apprentissages externes de 4 000 lignes en partagent 3 000. Leurs erreurs ont été utilisées à plusieurs reprises depuis P22. La recherche de poids P26/P31 réutilise des sorties déjà comparées. Le bootstrap par vendeur respecte la concentration des annonces mais ignore le réentraînement, les dépendances entre modèles de voiture et la sélection entre campagnes. L'audit lui-même est exploratoire. Aucun correctif a posteriori ne transforme 220319 en confirmation indépendante.

La [procédure P38](../campagne_p38/analyze.py) applique 5 000 tirages à 36 contrastes bilatéraux. Au quantile 0,05/(2 × 36), seules environ 3,5 observations bootstrap se situent dans chaque queue. Les bornes extrêmes sont numériquement fragiles pour des candidats proches. Le retard de 0,39 reste d'un autre ordre de grandeur. Les critères « 0,03, quatre plis, borne positive » combinent utilité pratique, stabilité et incertitude. Une borne contenant zéro laisse le gain indéterminé. Elle ne démontre ni équivalence ni inutilité.

**Hypothèses restées ouvertes.** La stabilité de la recette S9 fixe face à S8 sur des découpages jamais utilisés pour la sélection reste la question prioritaire. La [politique P15](../campagne_p15/BILAN.md) n'a franchi qu'un écran sur OOF globales, sans reconstruction strictement imbriquée. Le partage probabiliste de P28 n'a pas été mené à terme. P25-bis n'a pas isolé le réglage de la recette complète. Le rejet initial de P22 à 50/50 ne répondait pas à la question de sa contribution à 25 %, désormais mesurée sur développement. Rien n'établit qu'une de ces pistes incomplètes justifierait aujourd'hui une nouvelle campagne de modèles.

## 7. Reproduction et limites

Depuis la racine du projet, exécuter uniquement le script descriptif suivant pour régénérer le JSON.

~~~powershell
.\.venv-windows\Scripts\python.exe -B research/campagne_p39_validation/audit.py
~~~

Le JSON contient les tailles, fréquences, mesures par pli, comparaisons appariées, 19 standardisations et empreintes des fichiers consultés par le script. Les cohortes se terminent en 2007, 2011, 2014 et 2018. Les bornes de prix sont 50 000, 100 000, 200 000 et 400 000 MAD. La disponibilité des comparables est regroupée en 0, 1–4, 5–9, 10–19, 20–49 et 50 ou plus. Les choix descriptifs n'ont pas été optimisés pour reproduire le classement. Les scores historiques cités en dehors des vérifications explicites restent ceux des archives. Aucune opération Git, aucune soumission et aucun changement des modèles historiques.
