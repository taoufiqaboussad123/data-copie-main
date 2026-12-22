# P68 · Deux expériences de rupture soumises à décision

[Rapport et preuves](RAPPORT.md) · **Aucune des deux expériences n'a été lancée.** Les coûts sont des ordres de grandeur CPU locaux, hors développement et contrôle indépendant futur. Les propositions ne nécessitent aucune donnée, aucun poids préentraîné ni aucune carte externe.

| Priorité | Question décisive | Solidité de l'indice | Risque | Coût pour cinq plis |
|---|---|---|---|---|
| 1 | Une même variation locale explique-t-elle la concession minimale et le montant des autres remises, tout en laissant le zéro presque indépendant ? | Forte pour la dépendance, inconnue pour la MAE | Mauvaise spécification de la loi positive et des effets de lieu | 15–40 min |
| 2 | La position du prix dans sa distribution conditionnelle compte-t-elle plus que sa distance à une valeur prédite ? | Modérée pour le classement, faible pour le gain résiduel | Rangs mal estimés et groupes rares | 15–35 min |

Chaque candidat doit prédire directement la remise. Interdire comme entrées S8, S9, P22, S11, leurs résidus et leurs probabilités. S11 sert uniquement de témoin apparié. Aucun mélange prévu. Dans chaque candidat, les prix fermes sont traités par une décision fixe à zéro pour le premier essai, avec mesure séparée du coût par rapport à S11. À données actuelles, cette seule différence coûte 0,00172 point global. Les 100 erreurs ne définissent aucune variable, aucun poids et aucune règle d'affectation.

## 1 · Modèle spatial conjoint à trois réponses

### Hypothèse économique

Le refus peut dépendre des caractéristiques commerciales du vendeur. Lorsqu'il y a concession, une pression de marché locale peut augmenter la fréquence des petits montants et diminuer le montant des autres concessions. Une annonce à 0,3 apporte alors de l'information sur le montant qu'une autre annonce du secteur pourrait accepter. Une annonce à zéro apporte surtout de l'information sur le refus. C'est une hypothèse prédictive, aucune intention n'est observée.

**Preuves.** À courte distance entre particuliers, l'indice spatial du zéro est −0,039, celui du 0,3 est +0,368 et celui des erreurs de probabilité du 0,3 reste à +0,260. Quand les deux montants dépassent 0,3, l'indice des résidus S11 vaut +0,193. [Détail](espace.csv). La fréquence du zéro varie de moins d'un point dans le contraste orienté ajusté alors que celle du 0,3 varie de 37,46 points. [Contraste](contrastes.csv). Sur les négociables à remise nulle, S11 perd 0,163 point face à S9. Il gagne 0,354 sur les concessions de 0,3. Ces deux derniers chiffres conditionnent sur la réponse, ils ne sont pas des critères d'aiguillage.

### Formulation autonome

Pour une position s dans une ville et des variables observées X, apprendre les trois composantes simultanément.

- Pr(Y = 0 | X,s) = logistique(f₀(X)).
- Pr(Y = 0,3 | Y > 0,X,s) = logistique(fₘ(X) + u(s)).
- log(Y − 0,3) | Y > 0,3,X,s suit une normale de moyenne f₊(X) − λu(s), avec λ ≥ 0 et écart-type dépendant de l'ancienneté et de la présence km.

Le champ u est propre à chaque ville et centré sur les seules positions d'apprentissage. Son signe est fixé par le coefficient +1 dans la deuxième équation. Sa covariance de départ est Matérn 3/2, K(d) = (1 + √3 d/ℓ) exp(−√3 d/ℓ), avec ℓ = 0,015° fixé avant calcul d'après la décroissance descriptive. Une base de rang réduit sur une grille de 0,01° limitée aux cellules d'apprentissage occupées, plafonnée à 40 points par ville par sélection déterministe des plus éloignés, évite l'inversion d'une matrice 5 000 × 5 000. Les effets de ville sont séparés des déviations locales.

Les f sont des fonctions additives pénalisées de log-prix normalisé, année, moteur, fiscalité, km, indicateurs d'absence et de format, statut vendeur, photos et entretien, avec intercepts partiellement mutualisés marque/modèle et ville. Inclure les interactions préfixées log-prix × année, année × km et pente de log-prix par modèle régularisée. La référence de valeur apparaît dans la relation conditionnelle apprise. Aucun prix net reconstruit ne sert de cible intermédiaire.

Minimiser la somme des log-vraisemblances négatives et de la pénalité gaussienne du champ et des effets de groupe. Pour les montants au-dessus de 0,3, intégrer sur l'intervalle d'arrondi de largeur 0,1, tronqué au support [0,35,100]. Calculer la médiane de la loi complète en intégrant l'incertitude du champ, par approximation de Laplace puis quadrature à neuf points. En particulier, ne pas moyenner les médianes de chaque réponse. Si la matrice n'est pas définie positive ou si la convergence échoue, consigner un arrêt technique.

### Protocole minimal

1. Fixer une représentation identique pour les ablations. Transformer les variables et construire la base spatiale dans le seul train externe. Utiliser des pénalités fixées avant lecture des scores et conserver les mêmes choix sur les cinq plis.
2. Comparer **A0**, effet de ville sans champ, **A1**, champ uniquement dans la probabilité de 0,3 (λ = 0), et **A2**, champ partagé avec λ ≥ 0 estimé. A2 est le candidat principal. Aucun ajustement aux coordonnées de la validation.
3. Mesurer MAE contre S11 et A0, puis A2 contre A1. Rapporter Brier du zéro et du 0,3, couverture de la médiane, signe des erreurs autour des petites concessions et MAE par densité de points. Examiner aussi les particuliers, les professionnels et les annonces anciennes sans km. Aucun des sous-groupes ne peut remplacer le test global.
4. **Réfutation.** Si A2 ne bat pas A1, la transmission d'information au montant ne justifie pas sa complexité. Si A2 bat A0 mais perd contre S11, il existe un signal spatial sans rupture compétitive. Arrêt également si l'avantage disparaît en retirant une seule ville du bilan global.

**Différence avec l'historique.** P29 testait la censure sans processus spatial commun. P43–P48 agrégeaient les remises voisines. P53 lissait des résidus et P54 transportait un rang S11 dans une distribution empirique. Ici la géographie participe à l'estimation jointe de deux lois et le refus est distingué dès l'apprentissage. Les observations voisines ne sont pas des corrections ajoutées à une prédiction préexistante.

**Limites.** La corrélation des signes est faible. Le champ peut absorber de la composition de parc. La loi log-normale peut sous-représenter les queues et la contrainte de signe peut être fausse. La portée spatiale choisie après P68 est exploratoire. Une première passe technique, sur une subdivision interne du premier train, doit rester sous 8 min. Si elle échoue ou dépasse 40 min extrapolées, présenter le diagnostic avant tout calcul supplémentaire.

## 2 · Modèle conjoint de rangs de prix et de concessions par copule

### Hypothèse économique

Un surprix de 10 % peut correspondre à un positionnement banal dans un groupe hétérogène et exceptionnel dans un groupe homogène. Le prix contiendrait une information sur la négociation via sa rareté conditionnelle. Une copule décrit comment les positions dans deux distributions sont liées, indépendamment de leurs unités et de leurs dispersions.

**Preuves et contre-preuves.** Dans les groupes techniques stricts à grands écarts de prix, la remise est plus forte côté cher dans 79,1 % des 91 paires à km proches, contre 49,1 % des 108 paires avec une seule distance kilométrique manquante. Avec de petits écarts de prix et km proches, la fréquence est de 49,5 %. Les [rangs hors pli](rangs.csv) montrent une progression des médianes, mais S11 en capture déjà une grande partie. La sensibilité à la définition des comparables est importante. C'est un pari plus risqué que le premier.

### Formulation autonome

Définir X sans le prix ni aucune transformation du prix. Estimer deux lois marginales conditionnelles, celle des prix affichés F(P | X) et celle des remises G(Y | X). Les variables X contiennent les caractéristiques techniques, l'année, l'usage, les indicateurs de manque et le contexte commercial autorisé. Utiliser ville et fonctions lisses des coordonnées ajustées sur le train. Aucun identifiant ni message.

- Pour F, utiliser une régression de distribution sur log-prix avec position et dispersion variables, effets de marque et de modèle à partage partiel, et erreurs de Student à cinq degrés de liberté. La dispersion varie avec l'année et la présence de km. Conserver l'intervalle correspondant à la grille de 500 MAD.
- Pour G, ajuster un modèle ordinal cumulatif pénalisé aux coupures 0, 0,3, 1, 3, 5, 8, 12, 16, 22, 30, 40 et à la borne de support. Garantir l'ordre des seuils et partager les pentes. Conserver les deux masses exactes. Pour les autres classes, interpoler dans la distribution empirique des montants d'apprentissage de la classe avec repli linéaire si elle est vide.
- Coupler les marges par une **copule de Bernstein** de degré 4. La densité est une somme pondérée de produits de densités bêta de rangs 1 à 4. Poids non négatifs, chaque ligne et colonne de la matrice somme à 1/4. L'indépendance correspond à 1/16 par case, il reste neuf degrés de liberté. Pour les valeurs discrètes, intégrer la densité sur les rectangles de probabilité des classes de prix et de remise. Maximiser la log-vraisemblance de ces rectangles, avec rétrécissement vers l'indépendance. À la requête, calculer les probabilités des classes de remise conditionnelles à l'intervalle du prix observé, les normaliser et inverser à 50 %.

Cette construction évite de choisir un rang arbitraire à l'intérieur des masses. Les deux lois marginales sont d'abord apprises sur des lignes distinctes de celles dont on évalue les rangs. Une copule avec marges discrètes n'est pas identifiable de façon unique entre les coupures. Seules les probabilités observables et la MAE permettent de trancher.

### Protocole minimal

1. Sur les négociables d'un train externe, trois sous-plis produisent les deux marges hors pli. Dans chaque sous-pli, calculer niveaux rares, centrages, effets de groupe et statistiques de classe avec son seul apprentissage. Réestimer les marges sur tout le train externe pour la validation. Les petites catégories utilisent une distribution de repli par marque puis globale. Vérifier les couvertures et les cellules vides.
2. Comparer **B0** indépendance, **B1** copule unique et **B2** copules séparées km connu/absent, pénalisées vers la copule commune. B2 est la proposition principale. Ajouter comme contrôle économique simple le même modèle ordinal recevant seulement un écart à la médiane conditionnelle du prix, sans copule. Fixer toutes les pénalités avant évaluation. Aucun choix de degré à partir des résultats.
3. Comparer B2 à S11, B1 et au contrôle d'écart médian, sur toutes les annonces et dans les segments de support technique. Rapporter aussi la fréquence du zéro par quartile du rang et la calibration des classes. Une bonne prédiction du prix ne suffit pas.
4. **Réfutation.** Si B2 ne bat pas le contrôle d'écart médian, abandonner la rareté comme source de progrès. Si B2 ne bat pas B1 chez les km absents, abandonner l'hétérogénéité postulée. Refuser un effet limité aux 91 paires sélectionnées rétrospectivement. Arrêter le pilote si la loi du prix est manifestement non calibrée dans plusieurs cohortes ou si le temps extrapolé dépasse 35 min.

**Différence avec l'historique.** P18 prédisait des différences entre annonces exigeant des voisins. P23 rétrécissait une marge ponctuelle. P30 utilisait une vraisemblance paramétrique du prix par classe de remise. Ici les deux distributions sont apprises sans utiliser l'autre variable comme entrée, puis leur dépendance est estimée en espace de rangs avec contraintes marginales. C'est toujours une factorisation de loi jointe, comme P30. La nouveauté testable tient à l'invariance aux transformations croissantes et à la dépendance non linéaire, pas à l'identité de Bayes.

## Décision commune avant toute éventuelle exécution

- Commencer uniquement par la première approche après autorisation. Consigner les hyperparamètres, le solveur et les seuils d'arrêt dans un protocole avant ajustement. Aucun résultat oracle ni segment défini par la vraie remise ne sert à sélectionner une ligne.
- Comparer sur les mêmes cinq plis de développement, avec S11 archivé et le témoin mécanistique de chaque famille. Un pilote de coût utilise seulement le train du premier pli. Les contrôles ne lisent jamais les réponses d'un autre train externe pour décider d'un arrêt sur le pli courant.
- Exiger provisoirement un gain global ≥ 0,03, un gain sur au moins quatre plis, une moyenne toujours favorable en retirant chaque pli et une amélioration du témoin mécanistique. Pour qualifier une **rupture**, viser ≥ 0,08 sur le développement avec contrôle ultérieur indépendant. Ce sont des seuils de décision proposés, aucun gain n'est promis.
- Rapporter la sensibilité par ville, puis un stress test sur blocs géographiques contigus dans les seules données de développement si le pilote est concluant. Un bloc spatial teste l'extrapolation et ne remplace pas la tâche d'interpolation. Les paires ne sont pas indépendantes. Éviter un intervalle naïf par annonce. Prévoir une analyse par blocs avec sensibilité à la taille des blocs avant toute promotion.
- Les confirmations historiques restent intactes. Si un candidat passe ce filtre, demander une décision distincte pour une vérification préenregistrée. De nouveaux découpages des mêmes observations ne fournissent pas des étiquettes inédites. Aucun score public n'intervient dans la sélection.
