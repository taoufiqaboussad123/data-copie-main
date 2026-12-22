# P5 · Analyse exploratoire des erreurs de `decote_net`

**13 décembre 2026 · analyse statistique uniquement.** Référence conservée : `decote_net`, MAE locale P3 confirmée **3,20607**. Aucun modèle n’a été entraîné dans cette phase; aucune donnée test n’a été prédite. Les plis réservés **8173 et 9029** n’ont pas été consultés ni utilisés. La cinquième soumission n’a pas été modifiée.

## Résumé

Les résultats des deux validations OOF historiques P3 ont été réunis ligne par ligne pour décrire les erreurs, sans transformer leur moyenne en nouveau score de modèle. La MAE moyenne des deux validations demeure 3,20607. Les prédictions du modèle de valeur nette déjà archivées en OOF dans P2 ont servi uniquement à analyser les écarts de valorisation; elles n’ont pas été recalculées.

Trois constats ressortent :

1. Les erreurs les plus fortes sont surtout des remises importantes que `decote_net` sous-estime : dans les 5 % de lignes les plus difficiles, la remise médiane observée est 19,4 %, contre 3,72 % de prédiction; 70,8 % ont une remise d’au moins 15 %.
2. Ces difficultés sont reproductibles : 208 des 250 lignes les plus difficiles sont communes aux deux validations P3; la corrélation de rang des erreurs absolues est 0,921. Il s’agit donc majoritairement de profils systématiquement difficiles, pas seulement d’un découpage malchanceux.
3. Une statistique de dispersion par vendeur est prometteuse à étudier : parmi 114 vendeurs professionnels ayant au moins cinq annonces, la dispersion des remises observées est associée à l’erreur résiduelle OOF (corrélation 0,623). C’est un constat descriptif calculé avec les résultats existants, à valider sans fuite avant tout usage prédictif.

Les résultats complets sont dans les [tableaux CSV](.) et le [script d’analyse](analyser.py). Le calcul a pris quelques secondes; aucune optimisation coûteuse n’a été lancée.

## 1. Remises en montant, arrondis et concentrations

### Objectif et méthode

Le montant `price_mad_normalisé × discount / 100` donne l’équivalent en MAD de la remise indiquée. C’est un **montant impliqué par deux colonnes du dataset**, et non une mesure indépendante du prix effectivement payé. Les prix inférieurs à 1 000 suivent la conversion officielle déjà documentée : multiplication par 1 000.

Pour vérifier les concentrations monétaires, les prix et les remises observés ont été appariés tels quels puis comparés à 1 000 permutations de leur appariement, en conservant leurs distributions marginales. La statistique est la part des montants non nuls à moins de 1 MAD d’un multiple de 50, 100 ou 500 MAD. Ce test est descriptif; il ne prouve pas une règle de fixation du prix.

### Résultats observés

- Le montant impliqué a une médiane de **1 455 MAD**, une moyenne de **7 043 MAD**, un 90e percentile de **18 544 MAD** et un 99e percentile de **63 213 MAD**. Sa distribution est très asymétrique.
- Pour les remises non nulles, la part à moins de 1 MAD d’un multiple de 50 MAD vaut 8,03 %, contre 8,01 % en moyenne sous permutation (p empirique 0,482). Pour les multiples de 100 MAD : 4,05 % contre 4,39 % (p 0,860). Pour les multiples de 500 MAD : 0,72 % contre 0,89 % (p 0,893).
- Aucune concentration particulière à ces montants ronds n’apparaît par rapport au hasard d’appariement choisi. La forte discrétisation est plutôt visible dans la **cible en pourcentage** : toutes les valeurs sont enregistrées au dixième, 35,74 % valent zéro, 10,84 % valent exactement 0,3 %, et 64,46 % sont des multiples de 0,3 % (zéros inclus).
- L’erreur du modèle équivaut en moyenne à **4 481 MAD** et en médiane à **1 464 MAD**, après conversion par le prix affiché. Cette conversion ne change pas la métrique de la compétition, qui reste une MAE en points de pourcentage.

### Interprétation et limite

Les masses à 0 % et 0,3 % sont bien visibles, mais les montants en dirhams ne montrent pas de grille supplémentaire nette. Les expériences antérieures de régression directe en montant ont déjà échoué. Je ne recommande donc pas de répéter cette cible; la lecture en MAD est utile pour comprendre l’impact économique, pas pour remplacer la MAE en pourcentage.

## 2. Vendeur, prix affiché et valeur estimée

### Méthode

Les erreurs OOF P3 ont été regroupées selon le type de vendeur et `price_firm`. La position estimée du prix affiché a été calculée à partir du prix net prédit hors pli, archivé dans les résultats P2 de la méthode `decote_net` : `100 × (prix affiché − prix net attendu) / prix affiché`. Cette quantité est un écart de valorisation estimé, pas un prix de vente observé.

### Résultats observés

- Chez les annonces négociables, la MAE P3 est de **3,448** pour les professionnels et **3,670** pour les particuliers. Le résidu moyen `remise observée − prédiction` vaut respectivement +1,089 et +0,456 point : le modèle sous-estime en moyenne la remise, plus nettement chez les professionnels.
- Quand le prix estimé est proche ou inférieur au prix affiché, l’erreur est moindre. Dans le quintile supérieur de l’écart estimé, la MAE atteint **6,02** chez les professionnels négociables et **4,73** chez les particuliers négociables. Dans les quintiles inférieurs, elle est de 1,88–2,12 chez les professionnels et 2,85–3,76 chez les particuliers.
- Les annonces sous 49 500 MAD ont une MAE de 5,24 chez les professionnels et 5,30 chez les particuliers. Cependant, 95 % à 97 % de ces annonces concernent des véhicules immatriculés en 2011 ou avant, et les km manquent pour 32 % à 42 % d’entre elles. Le prix bas seul ne peut donc pas être tenu pour cause.
- La valeur nette estimée P2 a une erreur absolue moyenne d’environ **20 852 MAD**, soit 15,0 % du prix affiché en moyenne. La relation prix–valeur estimée est informative, mais imparfaite.

### Interprétation et limite

Le niveau élevé de l’écart estimé identifie des annonces dont le résultat de négociation est difficile, sans qu’une correction constante soit appropriée : le biais résiduel change selon vendeur et `price_firm`. Des interactions conditionnelles peuvent être testées dans le correcteur de résidus. Les interactions de gap dans le modèle principal, le gap non linéaire et les ensembles correspondants ont déjà été étudiés; la nouveauté devrait donc porter sur la correction conditionnelle **hors pli**, pas sur une nouvelle ablation générique de `gap`.

## 3. Observations responsables des plus grandes erreurs

### Méthode

Pour chaque ligne, la perte absolue est la moyenne des pertes de ses deux prédictions OOF P3. Le signe du résidu moyen indique une sous-estimation quand il est positif. Les mêmes lignes sont évaluées dans les partitions 731 et 1907. Les erreurs par groupe décrivent les résultats historiques et ne constituent pas une nouvelle validation indépendante.

### Résultats observés

- Le résidu signé moyen est **+1,012 point**; le résidu médian est zéro. Le modèle est donc globalement tiré vers le bas par la queue de fortes remises.
- Les 5 % d’observations les plus difficiles ont une MAE de **17,14**, un résidu moyen de **+12,90**, une remise médiane de 19,4 % et une prédiction médiane de 3,72 %. Les remises ≥15 % représentent 70,8 % de ce groupe.
- Ce groupe est composé à 72,8 % de véhicules anciens (≤2011), à 46,8 % d’annonces sans kilométrage, et à 35,6 % de prix fermes — contre 38,1 %, 16,3 % et 24,1 % dans tout le train. Les zéros ne représentent que 9,6 % de ce groupe, contre 35,7 % du train.
- Les 5 % d’erreurs les plus fortes concentrent **26,7 %** de la somme des erreurs absolues; le 1 % supérieur en concentre 8,0 %.
- Les annonces négociables représentent 84,9 % de l’erreur totale. Le segment ancien sans km (492 lignes) a une MAE de 6,812 et porte 20,9 % de l’erreur totale. Les prix fermes ont une MAE de 2,010; leur prédiction reste zéro selon la règle du meilleur candidat.
- L’écart entre les deux prédictions P3 a une médiane de 0,46 point et un 90e percentile de 2,66. Il est en moyenne de 1,38 point dans les 5 % d’erreurs les plus fortes, contre 0,95 ailleurs. La différence est modeste, mais cohérente avec une incertitude plus grande pour les lignes difficiles.

### Interprétation

Le principal risque de MAE se trouve dans la queue haute de la cible, parmi des véhicules souvent anciens ou incomplets. Le fait que les mêmes lignes restent difficiles dans les deux partitions suggère une information manquante de façon persistante ou une règle de négociation conditionnelle encore mal décrite. En revanche, le prix ferme impose une limite : 15,1 % de l’erreur totale provient de lignes dont la prédiction est fixée à zéro, et les exceptions aux prix fermes ont déjà été étudiées sans amélioration utile.

## 4. Régularités entre véhicules et vendeurs

### Résultats observés

- Après retrait de `id`, `discount` et `n_messages`, les 5 000 lignes ont des signatures complètes uniques; aucun doublon exact n’est observé.
- En regroupant par marque, modèle, année, moteur, carburant et boîte, 2 651 annonces appartiennent à 978 groupes répétés. L’écart-type médian des remises au sein de ces groupes est **3,90 points**. Les caractéristiques de véhicule seules ne déterminent donc pas le résultat de négociation.
- Parmi les 3 086 identifiants vendeurs, 129 reviennent plusieurs fois; 114 professionnels ont au moins cinq annonces et couvrent 1 991 lignes. Pour ces vendeurs, le quartile de plus forte dispersion des remises a une MAE résiduelle moyenne de 3,89 contre 1,69 dans le quartile le plus stable. La corrélation entre dispersion de remise par vendeur et MAE résiduelle vaut 0,623.
- Cette association est exploratoire : la dispersion calculée ici utilise toutes les remises d’un vendeur, y compris celles dont on mesure ensuite les erreurs. Elle ne peut pas devenir directement une variable de modèle. Les tailles de groupe et les types de véhicules peuvent aussi expliquer une partie de la relation.

### Limites de prédictibilité

Le dataset contient les caractéristiques structurées de l’annonce, mais pas le prix final vérifié, l’offre initiale de l’acheteur, les étapes de la négociation ni les motifs d’acceptation. Il ne contient pas le texte intégral de la description ni les images, seulement des mesures de longueur et le nombre de photos. `n_messages` est indisponible dans le test et reste exclu. Les remises élevées et la variabilité à véhicule comparable sont donc en partie difficiles à anticiper avec les variables autorisées. Les statistiques ci-dessus ne prouvent pas que toute cette erreur soit irréductible.

## Trois hypothèses P5 à meilleur potentiel

Les pistes sont classées selon leur signal empirique, leur nouveauté par rapport aux travaux antérieurs et leur coût estimé. **Aucun entraînement de ces candidats n’a été lancé.**

| Priorité | Hypothèse à tester ensuite | Justification empirique | Nouveauté et garde-fous | Coût estimé |
|---|---|---|---|---|
| 1 | **Dispersion résiduelle propre aux vendeurs récurrents** : calculer, uniquement dans les données de chaque pli d’apprentissage, une dispersion rétrécie des résidus vendeur (minimum d’annonces, lissage vers le type de vendeur), puis l’ajouter comme modulateur de confiance au correcteur. Ne pas encoder directement la moyenne brute des remises. | Corrélation descriptive 0,623 entre volatilité vendeur et MAE résiduelle; quartile de volatilité haute à 3,89 contre 1,69 pour la basse. Environ 1 991 annonces professionnelles appartiennent aux vendeurs assez répétés pour estimer cette statistique. | Les moyennes/peer predictions vendeurs et variables de professionnalisme ont déjà été testées; la nouveauté est l’information de **dispersion**, imbriquée et fortement rétrécie. Le test doit exclure chaque cible concernée et vérifier que le gain ne vient pas de quelques grands comptes. Les particuliers avec nouvel identifiant n’en bénéficieront pas. | Écran 2 plis : ~2–4 min; confirmations 8173 et 9029 après gel : ~13–16 min. Estimation fondée sur les durées P3, à mesurer. |
| 2 | **Correction de résidus conditionnelle au régime vendeur × écart prix–valeur × complétude** : apprendre dans les plis internes une médiane de résidu non linéaire, avec partage partiel entre groupes, plutôt qu’une correction globale identique. Cibler en priorité les négociables à gap élevé et les profils anciens/incomplets. | La MAE du quintile supérieur du gap atteint 6,02 chez les professionnels et 4,73 chez les particuliers. Les erreurs élevées sont sous-estimées en moyenne, et leur profil vieux/km absent est surreprésenté. | Les modèles principaux avec interactions de gap et le correcteur résiduel générique existent déjà. La nouveauté est de tester ces variables de régime ensemble **dans la correction imbriquée**, sur les mêmes plis, avec une règle de repli pour les groupes rares. Ne pas réentraîner un modèle gap générique ni reprendre les imputation/scénarios km P4. | Écran 2 plis : ~3–5 min; confirmation complète des deux graines : ~13–18 min. |
| 3 | **Calibration consciente du désaccord OOF** : estimer hors pli un indicateur de fiabilité à partir du désaccord entre plusieurs ajustements `decote_net`, puis laisser le correcteur utiliser ce désaccord seulement s’il prédit un biais ou une erreur directionnelle conditionnelle. | Le désaccord moyen vaut 1,38 point dans le top 5 % d’erreurs contre 0,95 ailleurs; les erreurs elles-mêmes restent stables entre partitions (corrélation 0,921). | Les ensembles de familles différentes ont déjà été testés; la nouveauté est l’usage du **désaccord comme signal de fiabilité**, pas une moyenne simple de modèles. Le désaccord entre partitions P3 est seulement un diagnostic, pas une variable d’entraînement valide : il faudra le reconstruire entièrement par prédictions croisées dans les plis de développement. | Écran 2 plis : ~5–8 min; confirmation potentiellement >20 min puisque plusieurs ajustements sont nécessaires. Priorité moindre si le temps est limité. |

### Ordre recommandé

Commencer par l’hypothèse 1 : elle utilise un signal empirique distinct des moyennes vendeurs déjà essayées et reste relativement peu coûteuse. Si elle ne gagne pas au moins 0,02 point sur un écran apparié sans dégradation sur particuliers, ne pas poursuivre. Tester ensuite l’hypothèse 2. Garder la calibration par désaccord comme piste de dernier recours en raison de son coût et du signal plus faible.

Pour toute confirmation future, figer entièrement la recette après l’écran de développement, puis utiliser **8173 et 9029** une seule fois comme partitions réservées. Ne pas les consulter lors de la sélection ou du réglage. Les deux validations P3 utilisées ici ont déjà servi à confirmer `decote_net`; leurs résidus sont informatifs mais ne sont pas une confirmation indépendante des nouvelles hypothèses.

## Reproductibilité et périmètre

Le script [analyser.py](analyser.py) lit `data/train.csv`, les prédictions P3 `oof_731_*.npz` et `oof_1907_*.npz`, ainsi que les estimations OOF de valeur nette P2 `decote_42_*.npz`. Il ne charge aucun objet modèle et ne lance aucun entraînement. La graine 5150 est utilisée pour les 1 000 permutations de montants.

Fichiers produits dans ce nouveau dossier : [résumé](summary.json), [segments de résidus](residual_segments.csv), [queue d’erreurs](error_tail.csv), [interactions vendeur/prix](seller_price_interactions.csv), [erreurs par gap et vendeur](residual_by_seller_gap.csv), [erreurs par niveau de prix](residual_by_price_seller.csv), [statistiques monétaires](monetary_amounts.csv), [test de concentrations monétaires](rounding_permutation.csv), [stabilité des erreurs](residual_stability.json), [volatilité vendeur](seller_volatility.csv), [répétitions véhicules](vehicle_repeatability.csv) et [doublons exacts](duplicate_signatures.csv).

Les informations utilisées sont les CSV officiels et les sorties OOF locales du challenge. Aucun dataset externe, modèle préentraîné, identifiant/token Kaggle, entraînement, nouvelle soumission, commit ou push n’a été utilisé ou effectué. Les fichiers de la cinquième soumission sont restés inchangés.
