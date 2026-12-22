# NHXDS · Audit indépendant et plan de recherche du 13 décembre 2026

**Décision proposée** — Valider une première série locale sur la qualité de la référence de prix, puis sur la distribution des remises. Aucun nouvel entraînement effectué. Les chiffres proviennent des CSV et des évaluations enregistrées.

## Ce que les scores permettent de dire

| Recette | KFold 42 | KFold 2025 | Vendeurs séparés | Moyenne descriptive | Kaggle public |
|---|---:|---:|---:|---:|---:|
| Segmentation prix ferme, âge et usage, références par modèle | 3,4389 | 3,4495 | 3,4457 | 3,4447 | — |
| Ajout de l’écart signé au prix estimé hors pli | 3,3196 | 3,3402 | 3,3293 | 3,3297 | 3,31446 |
| Correction médiane des résidus par arbres | 3,2836 | 3,3018 | 3,2960 | 3,2938 | — |
| Variante à calcul interne strictement imbriqué | 3,2863 | 3,3153 | 3,2860 | 3,2959 | — |

La référence publique 59821327 a gagné 0,26306 sur le précédent meilleur public, 3,57752. L’écart public/local de cette même recette est de −0,0152 environ. Aucun transfert automatique de cet écart à la correction résiduelle. Rang actuel 10e communiqué par l’équipe, rang 9 dans le manifeste antérieur.

Le mélange à 10 % de MLP atteint 3,2930 en moyenne, mais perd 0,0016 sur vendeurs séparés et son poids a été choisi sur KFold 42. Je conserve 3,2938 comme référence robuste. Les trois protocoles réemploient les mêmes 5 000 cibles. Leur moyenne ne mesure ni trois réplications indépendantes ni la précision du score privé.

## Où se trouve l’erreur

Contribution = effectif × MAE du groupe / 5 000. Les quatre premières lignes forment une partition. Les deux suivantes recoupent les précédentes. Moyennes des résultats historiques de la correction résiduelle.

| Annonces | Effectif | MAE | Contribution |
|---|---:|---:|---:|
| Négociables, km présents | 3 160 | 3,190 | 2,016 |
| Négociables, km absents | 634 | 6,254 | 0,793 |
| Fermes, particuliers | 598 | 3,399 | 0,407 |
| Fermes, professionnels | 608 | 0,644 | 0,078 |
| Négociables, année ≤ 2011 | 1 442 | 5,266 | 1,519 |
| Négociables, année ≤ 2011 et km absents | 492 | 6,707 | 0,660 |

À composition identique, garder zéro sur les prix fermes laisse 0,48486 point fixe. Les négociables doivent passer de 3,7018 à moins de 3,3146 pour 3,00, puis 2,6557 pour 2,50. Cela exige environ 10,5 % puis 28,3 % de réduction. Cibler uniquement les 634 kilométrages manquants exigerait un gain de 2,32 par ligne pour 3,00. Même une prédiction parfaite de ces 634 lignes laisserait environ 2,50076. Aucun de ces calculs ne constitue une borne sur le test.

## Lecture critique du projet

- Les trois CSV ont 5 000, 3 000 et 3 000 lignes. Identifiants uniques et disjoints entre train et test, ordre conforme au modèle de soumission. Les quatre CSV historiques de prédictions ont les bons identifiants. Les messages manquent sur 514 lignes d’apprentissage et tout le test. Le premier notebook conserve cette colonne dans les variables brutes et ajuste son texte sur train et test réunis. Son score local proche de 2,046 ne documente pas la faisabilité de 2,50. Le second notebook corrige la disponibilité des messages. Ses sections successives décrivent des décisions à des dates différentes.
- Les essais de variables, comparables, experts et segments ont précédé l’écart au prix de marché. Les moyennes par groupe et les modèles spécialisés bruts peuvent échouer alors que des écarts résiduels régularisés restent utiles. Dans research_features.py, trois interactions utilisent la modalité inexistante professional au lieu de dealer. Elles sont constantes dans les familles concernées. La recette publique utilise age_price et ne dépend pas de ces interactions. Le test ultérieur de professionnalisation utilise bien dealer.
- Le modèle auxiliaire de research_four_hypotheses.py estime le prix affiché avec aussi les caractéristiques du vendeur, le caractère ferme et la présentation. Cela peut absorber une partie de la marge commerciale. Son estimation hors pli repose sur un seul modèle par ligne d’apprentissage contre cinq moyennés en validation. La dispersion des écarts peut donc changer. La correction historique réutilise les transformations du pli externe dans les plis internes. Aucune cible de validation externe identifiée dans ce calcul. Le contrôle imbriqué rassure, mais change aussi les données et le nombre de plis du modèle de prix interne.
- L’essai antérieur séparant zéro et remise positive (3,5507 sur 42) précède l’écart de marché et ignore la masse à 0,3. Les essais en montant (7,1339 et 15,0728 sur 42) divisent par des prix parfois minuscules et optimisent une perte monétaire sans pondération inverse. Ils ne tranchent pas la question d’une référence de transaction corrigée. CatBoost et LightGBM directs autour de 3,39 sur 42, splines, KNN, imputation ponctuelle, segmentation par ancienneté, apprentissage multitâche et distillation n’ont pas établi de gain stable face à la référence actuelle. Le proxy de messages avait un autre comparateur.
- Le dépôt ne contient qu’un commit initial. Une partie du travail reste hors Git. Les utilitaires d’ajout au notebook et plusieurs scripts de recherche réécrivent des chemins fixes. Le script final de marché importe des fonctions extérieures à l’archive. Les références vérifiées par empreinte ne figent donc pas toutes les dépendances. CatBoost est importé au chargement de research_advanced_candidates.py, dont dépend la correction, mais absent de pyproject.toml. Le rapport racine reste un canevas. Ne pas relancer les anciens points d’entrée en place.

## Hypothèses classées

### 1. Potentiel élevé · Distinguer valeur du véhicule et stratégie d’affichage

63 prix train et 34 test sont inférieurs à 1 000, tous chez des particuliers. Les autres commencent à 6 500 et 6 000. Multiplier les petits prix par 1 000 restitue partout la grille de 500 MAD. Les cylindrées supérieures à 10 concernent 229 et 118 annonces, toutes professionnelles. Dans chaque fichier, 23 vendeurs emploient exclusivement cette convention. Conserver les indicateurs de format après conversion probable en litres. Vérifier les cas contre version et puissance fiscale. Les unités restent une hypothèse.

Comparer à architecture fixe les corrections de prix seules, de cylindrée seules, puis les deux. Recalculer toutes les références, ratios et logarithmes en mémoire. Mesurer l’effet sur les lignes ordinaires qui partagent un modèle avec une annonce atypique. Si le gain se limite aux anomalies, ne pas l’extrapoler.

Puis opposer une estimation du prix par caractéristiques physiques seules à celle incluant le contexte commercial. Mesurer les deux écarts et leur différence. En variante, apprendre sur les seules lignes d’apprentissage le logarithme du prix net P × (1 − remise/100), à partir du véhicule seul. La valeur nette est une cible auxiliaire supervisée, jamais une entrée observée. Exclure absolument la ligne et le pli évalués de tout apprentissage qui en dépend, y compris lors de la correction des résidus. Comparer au prix affiché avec les mêmes entrées et plis. Abandonner si la MAE de remise ne progresse pas, même si l’estimation du prix s’améliore.

### 2. Potentiel élevé · Estimer la médiane autour de deux masses

Sur 3 794 négociables, 772 remises valent zéro et 532 valent 0,3. Chez les professionnels, la proportion cumulée passe de 42,0 % à 54,4 % entre ces seuils, contre 7,2 % à 22,2 % chez les particuliers. Le seuil médian est donc particulièrement sensible chez les professionnels.

Comparer à variables identiques une régression médiane et une distribution conditionnelle estimée aux seuils 0, 0,3, 1, 2, 4, 6, 8, 12, 16, 24, 32 et 40. Calibrer sur prédictions internes, rendre les probabilités cumulées monotones, inverser à 50 % en respectant les deux masses. Contrôler calibration et MAE par type de vendeur. Une meilleure probabilité de zéro seule ne suffit pas. Pour les prix fermes, 191 remises positives sur 1 206. Ne quitter zéro que si un sous-groupe identifié hors pli franchit durablement 50 % et améliore la perte appariée.

### 3. Potentiel intermédiaire à élevé · Modéliser la décote et son incertitude

La dernière année observée est 2018. Le kilométrage médian observé est de 1 500 en 2018, 14 000 en 2017 et 45 000 en 2015. L’âge calculé depuis 2026 conserve le classement mais modifie les ratios. Comparer le rang de kilométrage par cohorte et carburant à km/âge, avec repli vers l’année seule. Pour les valeurs absentes, estimer des quantiles de prix conditionnels et tester l’écart rapporté à leur largeur. Ne pas supposer que les kilométrages observés représentent les manquants. Tester séparément les informations de version transférables (puissance bhp, transmission, finition). 1 531 versions test renseignées sont inédites. Mesurer les gains sur véhicules anciens et versions inconnues.

### 4. Potentiel ciblé · Politique des vendeurs récurrents

Les 1 824 annonces de particuliers du test proviennent de nouveaux identifiants. Pour les professionnels, 1 175 sur 1 176 correspondent à des vendeurs connus. Estimer uniquement dans les plis d’apprentissage, avec rétrécissement vers la moyenne professionnelle, la fréquence résiduelle de faibles remises après contrôle du véhicule et du prix. Repli neutre pour les inconnus. Comparer à un placebo permutant les vendeurs professionnels et vérifier la sensibilité au retrait des plus gros vendeurs. Réserver ce test à un usage autorisé des identifiants vendeurs.

## Protocole proposé pour validation

1. Confirmer le règlement officiel. Le README indique une MAE en points de remise, une soumission quotidienne par équipe et un dépôt privé reproductible. Le vérificateur impose id,discount et 3 000 identifiants uniques avec valeurs finies. Les bornes 0 et 100 déclenchent des avertissements si dépassées. La page Kaggle renvoie une page introuvable dans la session accessible. Vérifier Rules et Data avant entraînement, notamment aide IA, données, identifiants et contraintes d’évaluation. Aucune donnée externe, aucun message, aucun ordre de ligne ni identifiant d’annonce comme variable. Aucun ajustement sur le test.
2. Après accord, reproduire les références 3,3297 et 3,2938 et le contrôle imbriqué dans un répertoire inédit. Enregistrer versions, empreintes, plis, prédictions hors pli par ligne, durées et résultats négatifs. Ne générer aucun CSV de soumission. Arrêter pour diagnostic si un écart supérieur à 0,001 reste inexpliqué.
3. Première série limitée aux hypothèses 1 et 2. Comparer chacune à son témoin immédiat sur les mêmes plis. Évaluer séparément puis ensemble uniquement si les gains sont cohérents. Préférer la MAE par ligne sur partitions aléatoires pour reproduire le recouvrement des vendeurs, sous réserve du protocole officiel. Garder GroupKFold comme contrainte de robustesse. Afficher séparément particuliers, professionnels connus et inconnus, prix fermes, km manquants et unités atypiques.
4. Figer un seul candidat avant deux nouvelles partitions à cinq plis (731 et 1907). Refaire toute sélection adaptative dans les plis internes si elle entre dans la recette. Les nouvelles partitions vérifient la sensibilité au découpage, elles ne créent pas de nouvelles observations. Calculer les différences absolues de perte par ligne (perte de référence moins perte candidate), moyennées par ligne entre répétitions, puis un intervalle bootstrap à 95 % par vendeur, stratifié par type, sur 2 000 tirages. Cet intervalle conditionnel ne couvre pas toute l’incertitude du réentraînement.
5. Seuils proposés avant essai pour promouvoir un candidat généraliste : gain moyen ≥ 0,02, signe favorable sur chaque nouvelle partition, borne basse positive et dégradation vendeur séparé ≤ 0,01. Qualifier de substantiel un gain confirmé ≥ 0,10. Sinon conserver la référence et documenter l’échec. Pour envisager 2,50, exiger d’abord une trajectoire vérifiée vers 3,00 et un mécanisme expliquant une part supplémentaire mesurable de l’erreur.

## Traçabilité

Depuis la racine, exécuter `.venv-windows\Scripts\python.exe -B research/audit_20261213/constats.py` pour les contrôles descriptifs sans entraînement. Sources principales dans models/references, price_gap_ablation, oof_residual_correction_results, missingness_local_results et family_diversification_results du 13 décembre. Les scores antérieurs sont lus dans les résultats enregistrés. Aucun modèle binaire n’a été désérialisé. Aucun envoi, commit ou push n’est prévu dans cette validation.
