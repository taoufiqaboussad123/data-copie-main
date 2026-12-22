# P89 — Hypothèses préenregistrées

Date : 18 décembre 2026. Référence locale : T4 OOF seed 84471613 = 2,94481; seed 84471614 = 2,95445. Les deux seeds couvrent les mêmes 5 000 annonces : seule la première, fixée ici avant les expériences, servira au dépistage; les résultats de la seconde ne seront pas traités comme confirmation indépendante. Aucun accès au leaderboard ni aux cibles test.

## Audit des doublons avant expérience

| Hypothèse / expérience | Précédent et statut | Différence scientifique requise | Coût estimé | Arrêt / succès |
|---|---|---|---:|---|
| P1 — loi génératrice déduite de la grille de 0,1 et des atomes | P14/P22/P29/P69 ont séparé les masses et modélisé la queue; P84 a testé les grilles monétaires par permutations conditionnelles sans signal prédictif; P86 a trouvé des pics descriptifs non identifiés | Ici, seulement décrire les valeurs exactes, l'arrondi et les variations conditionnelles; ne jamais imposer une grille MAD ni transformer la distribution en contrainte dure | Faible, descriptif | Arrêt si les pics disparaissent sous conditionnement ou ne se reproduisent pas dans les plis; un motif descriptif seul ne devient pas candidat |
| P2 — relations symboliques parcimonieuses | Aucun PySR/gplearn/régression symbolique recensé dans les campagnes locales; prix net/marché et ratios ont déjà été beaucoup testés (P2/P5/P7/P23/P30/P36/P54/P68/P76-P80/P84) | Bibliothèque fermée d'expressions exactes en prix log, âge, km log, rapports et produits; sélection interne exclusivement; pas de prix net reconstruit ni de grille monétaire | Faible à moyen | Arrêt si médiane symbolique perd contre T4 de plus de 0,01 ou ne gagne pas 3/5 plis; candidat uniquement si gain >=0,03, IC apparié vendeur positif et direction stable sur les plis |
| P3 — ajouter expression symbolique à T4 | Aucune feature symbolique validée; les blends et gates P88 sont quasi nuls | Non testable sans reconstruire T4 avec cette feature dans toutes ses couches imbriquées. Comparer une formule autonome à T4 ne prouve pas qu'elle améliore T4 | Non lancé sans pipeline exact | Exiger un pipeline T4 imbriqué; pas d'approximation substitutive |
| P4 — correction des résidus T4 | Correcteurs testés historiquement (P6/P10/P17/P20/P32); P32 ne justifie pas le correcteur dans sa configuration; P88 n'a pas de correcteur T4 propre | Il faut générer les prédictions T4 d'apprentissage imbriquées à l'intérieur de chaque pli externe. Les OOF P83 seules ne suffisent pas pour entraîner un correcteur externe sans risque que les résidus train dépendent des cibles du pli tenu à l'écart | Très élevé sans modèle T4 sérialisé | Ne pas entraîner à partir d'OOF aplaties. Reprendre uniquement si les prédictions de base imbriquées sont disponibles et si la sélection alpha est intérieure; arrêt si gain <0,01 ou signe instable |
| P5 — modèles fondamentaux TabPFN/TabICL | P35/HANDOVER consignent l'interdiction historique des modèles préentraînés; aucun TabPFN/TabICL reproductible n'est documenté en P0-P88. La seule présence d'un paquet logiciel ne prouve pas que les règles l'autorisent | Règles locales examinées avant utilisation; aucun modèle préentraîné autorisé par les instructions de recherche historiques | Non autorisé dans ce protocole | Non lancé. Réouvrir seulement avec une preuve de règles compatibles et un protocole distinct |
| P6 — régimes latents de négociation | P14 (mixture logistique) perd; P86 descriptif seulement; P86-bis mixture de Laplace perd de 0,054 vs S12; P88 ordinal partagé perd de 0,882 | Aucune nouvelle preuve de régimes identifiables; donc aucun nouveau fit latent | Coût évité | Abandon, sauf découverte préalable d'un marqueur de régime mesurable au test |

## Protocole P2

- Données : `data/train.csv`, `discount` uniquement comme cible; exclure `id`, `n_messages` et toute colonne indisponible au test. Aucun jeu externe.
- Validation externe : exactement les cinq plis et indices P83 seed 84471613, chargés depuis les NPZ archivés. Une seule passe, annoncée ici avant le résultat.
- Validation interne : 3 plis stratifiés au niveau vendeur si une partition groupe est déjà compatible; sinon `GroupKFold` par `seller_id`, graine fixe sans cible. La recherche ne voit que le train externe.
- Perte de sélection et d'évaluation : MAE; prédiction médiane via quantile 0,5. Expressions normalisées sur le train de chaque pli. Le degré maximal est 2; aucune recherche libre de constants/exposants.
- Bibliothèque figée : `log1p(price_mad)`, `age=2026-reg_year`, `log1p(km)` avec indicateur de km absent, interactions deux à deux entre ces bases, ratios bornés (prix/âge, km/âge, prix/km) après unités et seuils déclarés dans le script. Les catégories ne sont pas transformées en relations arbitraires; les effets de prix ferme et vendeur ne sont pas appris par cette formule.
- Contrôle : T4 OOF P83 de chaque pli, sans refit. Rapport des cinq MAE appariées, gain (T4 - candidat), intervalle bootstrap vendeur sur les différences par annonce, MAE combinée, simplicité des formules et stabilité des coefficients.
- Confirmation indépendante : aucune partition encore inutilisée identifiée à ce stade. Les cinq plis 220319 ont été réutilisés dans de nombreuses campagnes; les graines P83 couvrent les mêmes lignes. Tout résultat est un dépistage exploratoire, même si un IC apparié est positif.

## Sécurité des artefacts

Les rapports, scripts, config et sorties sont écrits uniquement dans `research/campagne_p89/`. Les anciens OOF et modèles ne sont pas modifiés. Aucune soumission Kaggle.


## Amendement après audit segmentaire — version v2

Le premier essai a forcé à zéro les annonces `price_firm=1`, en supposant à tort que la baseline T4 faisait de même. L'audit P88 confirme l'identité de S11/T3 sur les prix fermes, mais pas une contrainte à zéro. Cet essai v1 et son évaluation globale sont donc conservés comme diagnostic, marqués **protocole invalide** et exclus des conclusions principales.

Le protocole amendé `PROTOCOL_AMENDMENT.md` conserve exactement la bibliothèque continue et la grille alpha, mais entraîne une régression médiane sur toutes les annonces avec l'indicateur original `price_firm`. Il est exécuté après observation de v1 : il est post-découverte et exploratoire, sans statut confirmatoire. Aucun autre changement ou retuning n'est autorisé.
