# P20 — audit préalable de l’optimisation de P12

**Statut : audit seulement. Aucun modèle n’a été entraîné ou ajusté.** P12 reste figé à 3,15903 de MAE locale; S7 et les partitions 8173/9029 restent intacts.

## Configuration actuelle de P12

P12 est le mélange fixe 50/50 des branches S5 et S6. Elles partagent la génération du prix de marché, le HGB de remise, le prétraitement et le correcteur de résidus. `price_firm=1` donne directement une remise nulle; les HGB sont ajustés aux seules annonces négociables.

| Composante | Configuration documentée | État des essais antérieurs |
|---|---|---|
| Prix de marché utilisé dans l’écart au marché | LightGBM `regression_l1`; 350 arbres; 20 feuilles; taux 0,03; minimum 35 observations par enfant; `reg_lambda=5`; 4 threads | Le modèle et sa fonction dans le pipeline ont été comparés à d’autres représentations de prix. Pas de recherche documentée de ses hyperparamètres sous le pipeline P12 complet. |
| Auxiliaire Ridge S5/S6 | `DictVectorizer`; Ridge `alpha=1.5`, solveur `lsqr`, `tol=1e−6`, intercept par défaut; cible log du prix net; moyenne des estimations log OOF | Alpha, solveur et tolérance gardés fixes depuis P2/P3. P9 a testé lambda de cible, pas alpha; λ=2 n’a pas amélioré la référence. |
| HGB principal de remise, S5 et S6 | perte quantile, quantile 0,5; 300 itérations; 15 feuilles; taux 0,08; L2=3; minimum 25 observations par feuille; arrêt anticipé désactivé | Ces valeurs ont été comparées dans l’ancien HGB avec références de prix : HGB moins profond et régularisation renforcée perdaient face à la référence sur les graines 42 et 2025. Ce dépistage ne portait pas sur le pipeline auxiliaire S5/S6 final. Sous P9–P19, ces paramètres sont restés fixes. |
| Correcteur HGB des résidus, S5/S6 | quantile 0,5; 120 itérations; 7 feuilles; taux 0,04; L2=8; minimum 45 observations/feuille; arrêt anticipé désactivé | La présence/type de correction a été comparée (P3/P6/P15); ses paramètres n’ont pas fait l’objet d’une recherche systématique dans le pipeline P12. P15 a choisi l’inaction après validation de sa politique, sans changer ce correcteur. |
| Facteurs latents S6 | rang 2; ALS 24 itérations; pénalités modèle=1,5 et année=1,5; lissage temporel=3 | P10 a comparé rang 2 au rang 0. Rang 2 n’a pas passé le seuil de gain et n’a été confirmé que comme branche du mélange P12. Rang 4 et les pénalités/itérations n’ont pas été explorés. |
| Encodage / imputation | numériques : médiane + indicateur de manque; catégories : OneHotEncoder, modalités rares regroupées à fréquence 10, inconnues ignorées; matrice dense | Réutilisés dans plusieurs campagnes, mais seuil 10 et stratégie d’imputation non comparés dans P12. |
| Mélange | S5/S6 à 50/50 | P12 a évalué les poids 0, 0,25, 0,50, 0,75 et 1 sur les cinq plis, avec vérifications hors pli. 50/50 est déjà choisi; ne pas le retuner dans le premier bloc. |
| Validation / imbriquement | cinq plis externes, graine historique 947123; trois plis internes pour les résidus; auxiliaires et correcteur reconstruits dans les sous-plis | Protocole plutôt qu’hyperparamètres de modèle. Le garder identique à l’intérieur des blocs et ne jamais exploiter les plis 8173/9029. |

Les graines aléatoires par pli ne sont pas des paramètres à optimiser. Les autres réglages des bibliothèques restent leurs valeurs par défaut dans l’environnement verrouillé; ils devront être explicitement figés dans le manifeste P20 avant entraînement.

## Essais déjà disponibles et courbes

L’ancien benchmark HGB sauvegardé dans `notebooks/mae_model_improvement.ipynb` rapporte, avec références de prix mais sans l’auxiliaire S5/S6 :

| Configuration historique | Graine 42, MAE | Graine 2025, MAE | Lecture |
|---|---:|---:|---|
| HGB de référence, 15 feuilles / 25 minimum / L2 3 | 3,57630 | 3,57197 | Référence de l’ancien pipeline |
| Petites feuilles, plus d’itérations et régularisation accrue | 3,73822 | 3,74135 | Perte marquée; ne pas reprendre comme réglage candidat prioritaire |
| Régularisation renforcée | 3,59366 | 3,58550 | Légère perte; informatif, mais pas sur P12 |

Ces résultats montrent qu’une baisse de complexité n’est pas automatiquement meilleure; les écarts restent propres à cet ancien pipeline. P12 a d’autres auxiliaires et une correction imbriquée.

Aucune courbe d’apprentissage train/validation n’est archivée pour les composants actuels de P12. Les HGB et LightGBM ont l’arrêt anticipé désactivé; les artefacts conservent des MAE par pli, pas de trace de perte par itération. P10 rapporte 24 itérations ALS et ses MAE finales, sans historique de l’objectif. Les fichiers d’historique de P13 concernent un optimiseur différent et ne renseignent pas les courbes de P12. Il n’existe donc pas de diagnostic direct du gap train-validation ni du moment où les arbres commencent à surajuster.

## Risques d’ajustement

- **HGB principal :** environ 3 035 observations négociables dans un train externe typique. Quinze feuilles, 25 observations minimales et L2=3 limitent chaque arbre, mais 300 étapes à taux 0,08 sans arrêt anticipé peuvent encore ajuster le bruit. À l’inverse, 15 feuilles et des catégories regroupées à 10 peuvent lisser des effets rares et sous-ajuster certaines interactions.
- **Correcteur :** 7 feuilles, minimum 45, L2=8 et seulement 120 étapes sont plutôt prudents sur des résidus déjà bruités. Le risque de surajustement est réduit; le risque de sous-ajustement des effets conditionnels plus locaux est plausible. Aucune courbe ne le confirme.
- **Auxiliaires :** le Ridge est stable, mais alpha=1,5 n’est pas justifié par une comparaison; une régularisation trop faible peut amplifier les modalités rares, trop forte peut effacer les interactions hiérarchiques. Le LightGBM du prix de marché est lui aussi peu documenté en sensibilité de capacité.
- **ALS S6 :** rang 2 régularisé reste une dimension d’architecture incertaine. P10 a trouvé un gain final de seulement 0,01067 face à S5, IC vendeur incluant zéro; augmenter le rang en premier serait coûteux et peu motivé.
- **Mesure :** la MAE 3,15903 provient des plis déjà réutilisés dans plusieurs campagnes. Une nouvelle sélection sur ces mêmes étiquettes ajouterait du biais de recherche. Les scores publics ne seront pas des critères de sélection.

## Paramètres à plus fort potentiel

1. Capacité du HGB principal : `max_leaf_nodes`, puis `min_samples_leaf` et L2, sans les changer simultanément. C’est le prédicteur direct de la médiane de remise dans les deux branches.
2. Capacité du correcteur : nombre de feuilles / minimum par feuille; à étudier seulement si le HGB principal montre un signal robuste.
3. Ridge alpha : influence l’écart de valeur auxiliaire transmis au HGB, mais a été maintenu fixe et peut avoir une forte influence indirecte.
4. Capacité du LightGBM de prix : `num_leaves` et `min_child_samples`, puis `reg_lambda`; à garder séparée du Ridge car les deux auxiliaires partagent l’écart au marché.
5. ALS S6 : pénalités et itérations après les autres blocs seulement; ne pas retoucher le rang à ce stade. Le mélange 50/50 est fixé.

La perte quantile 0,5 n’est pas une dimension à chercher : elle correspond directement à la médiane visée par la MAE. Garder le schéma de caractéristiques, le traitement des prix fermes, les poids du mélange, les partitions internes et tous les autres composants fixes pendant chaque bloc.

## Plan proposé avant tout entraînement

### Premier bloc : capacité du HGB principal uniquement

Comparer `max_leaf_nodes ∈ {7, 15, 23}`, en gardant le reste de P12 strictement fixe. Le 15 actuel est le témoin; 7 est une version plus lisse; 23 teste un peu plus de capacité sans recherche large. Aucun réglage simultané de `min_samples_leaf`, taux, L2 ou correcteur.

- Validation imbriquée : cinq plis externes avec la graine fraîche proposée **170319** (absente des campagnes archivées); à l’intérieur de chacun, mêmes trois plis internes pour comparer les trois réglages. Rejouer aussi P12 inchangé sur ces partitions pour établir le témoin local comparable. L’évaluation externe mesure le réglage sélectionné par le protocole interne, pas le meilleur paramètre choisi sur ses propres plis.
- Les mêmes partitions sont utilisées pour les trois valeurs de `max_leaf_nodes`; le pipeline complet S5/S6 est reconstruit dans chacun des plis, y compris les auxiliaires et le correcteur résiduel. Réutiliser seulement les matrices/prédictions auxiliaires qui sont mathématiquement indépendantes de la capacité HGB.
- Futility stop interne : après les deux premiers plis **internes de chaque train externe**, éliminer un réglage uniquement s’il est au moins 0,05 MAE plus mauvais que 15 sur les deux, et si ce constat apparaît dans au moins quatre des cinq trains externes. Sinon terminer les trois plis internes. Aucun arrêt ni choix n’est fondé uniquement sur les deux premiers plis historiques externes.
- Retenir un changement uniquement si le protocole extérieur montre un gain moyen ≥0,03, un gain dans au moins 4/5 plis, et un IC apparié bootstrap par vendeur dont la borne basse est positive. Les partitions 8173/9029 restent réservées.

Après le bilan de ce bloc, si le signal passe le seuil, le bloc suivant ne change qu’un seul paramètre : `min_samples_leaf ∈ {15, 25, 45}` autour du HGB retenu. Le correcteur, Ridge et LightGBM ne sont pas inclus dans ce premier bloc. S’il n’y a pas de gain robuste, arrêt de P20 sans déplacer les paramètres. La référence P12 à 3,15903 reste conservée; la MAE de P12 sur la nouvelle graine servira de témoin apparié et ne sera pas supposée identique.

### Nombre d’ajustements et coût estimé

Pour le premier bloc, au maximum : **3 valeurs × 5 trains externes × 3 plis internes = 45 évaluations internes du pipeline**, puis **5 évaluations externes** du réglage sélectionné et **5 évaluations externes de P12 inchangé** pour établir la comparaison appariée, soit **55 évaluations de pipeline**. Chaque évaluation comprend les deux branches S5/S6 et leur calcul auxiliaire/correcteur imbriqué; l’ordre de grandeur est d’environ **550 ajustements HGB** (base et correcteur réunis), plus les Ridge, LightGBM et facteurs associés. Ce ne sont pas 55 simples appels à un arbre.

Estimation de durée : **18–28 minutes** pour ce premier bloc avec mise en cache des calculs auxiliaires communs; sans cache, le haut de la fourchette peut être dépassé. Cette estimation s’appuie sur les exécutions P17 (191 s pour cinq plis S5/S6) et P10 (246 s pour le rang 2 complet), puis sur le coût supplémentaire des plis internes de sélection. Le bloc `min_samples_leaf`, s’il est justifié, coûterait approximativement 18–28 minutes supplémentaires. Aucun de ces entraînements n’a été lancé pendant l’audit.

## Décision à ce stade

Le plus grand manque de preuve concerne la capacité du HGB direct, puis alpha Ridge et les paramètres du correcteur. Le bloc proposé s’attaque d’abord à la capacité du HGB principal, garde toutes les autres composantes immobiles et utilise cinq plis externes plus sélection interne. Le coût maximal estimé du premier bloc est 25 minutes. **P20 reste au stade audit/plan; attendre l’accord sur ce protocole avant les calculs.**
