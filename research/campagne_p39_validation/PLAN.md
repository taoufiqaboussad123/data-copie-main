# P39 · Deux actions de validation

**Statut — protocole proposé, aucun calcul de confirmation lancé.** Les partitions 8173 et 9029 n'ont été ni générées, ni inspectées, ni utilisées. Leur ouverture éventuelle requiert une autorisation explicite distincte. S9 reste intacte.

## Action 1 · Garder 220319 pour le développement et distinguer les motifs de rejet

**Justification.** Les professionnels connus représentent 100 % des annonces professionnelles en validation et 99,91 % dans le test. À 4 000 références, le triplet marque–modèle–année est connu dans 77,64 % des validations et 76,85 % des annonces test. Le GroupKFold retire tous les professionnels connus. Le remplacer systématiquement au KFold modifierait la population évaluée. L'hybride améliore surtout la régularité du nombre de professionnels.

Pour toute lecture future des résultats, conserver la MAE non pondérée sur les 5 000 lignes comme critère principal. La comparaison minimale comporte les identifiants et indices alignés, la recette évaluée, le gain apparié, ses cinq valeurs par pli, l'étendue après retrait d'un pli, l'erreur type par vendeur et par marque-modèle. Utiliser la répartition en 16 cellules type de vendeur × prix ferme × année ≤ 2011 × km absent comme contrôle descriptif fixe. Ne pas choisir la pondération la plus favorable. GroupKFold reste un test de résistance aux nouveaux vendeurs, l'hybride une analyse secondaire. Aucun nouveau calcul de modèle n'est demandé pour ces deux protocoles.

Séparer les décisions suivantes dans le registre des campagnes.

| Statut | Sens et cas actuels |
|---|---|
| Inférieur sur les plis disponibles | Les estimations directes précises de P37 et P38 perdent au moins 0,38 point face à S9 sous les 19 pondérations étudiées pour les deux meilleurs candidats. Ces recettes ne justifient pas une confirmation. |
| Incertain | P31 gagne 0,00844, mais seulement 0,00038 sans le premier pli. Le rang des deux meilleurs modèles directs change selon le pli retiré. |
| Incomplet ou portée réduite | P28 sur un pli, P15 sans imbrication complète, P25-bis avec substitut de sélection. Aucune conclusion générale sur les familles. |
| À confirmer | S9 fixe contre S8, +0,02267 sur cinq plis favorables. Gain inférieur à 0,03 et positif après retrait de chaque pli. |

Le seuil historique de 0,03 reste un repère d'importance pratique. Il ne démontre pas l'absence de gain. Une absence de significativité ne vaut pas équivalence. Les deux notions sont séparées dans le protocole ci-dessous. Aucun changement de règle rétroactif ne promeut un candidat historique.

## Action 2 · Confirmation préenregistrée de S9 fixe face à S8

### Question et degré d'indépendance

Le remplacement de 25 % de S8 par P22 partagé améliore-t-il la MAE lorsque l'on change le découpage, sans sélectionner de nouveau poids ? La confirmation porte sur la **recette effective envoyée**, pas sur la recherche d'alpha de P26. Aucun autre candidat, aucun réglage, aucun choix d'architecture.

Deux nouvelles partitions des mêmes 5 000 lignes apportent une indépendance du choix des découpages si elles n'ont pas été consultées. Les cibles restent celles qui ont servi au développement. On ne pourra donc pas annoncer une validation totalement indépendante sur de nouveaux véhicules. Une telle affirmation nécessiterait des observations officielles étiquetées qui n'auraient participé à aucune décision. Elles ne sont pas disponibles pour cet audit. Le test non étiqueté ne peut pas jouer ce rôle localement.

### Gel avant tout accès, même après autorisation

1. Consigner l'accord, la date, ce plan, les versions des dépendances et les empreintes du train et des sources. Le [diagnostic](diagnostic.json) fournit les empreintes de départ. Train attendu, SHA-256 `a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0`. Archiver les dépendances importées et l'environnement complet lors du gel. Créer un dossier inédit. Ne jamais réécrire les archives S8, P22, P26 ou S9.
2. Figer un lanceur local qui n'appelle aucun finaliseur d'envoi. Réutiliser seulement les fonctions de prédiction de [S8](../submission8/prepare.py) et les fonctions features et distribution de [P22](../campagne_p22/run.py). Préserver leurs paramètres, le calendrier des graines internes et le décalage de la branche diversifiée. Aucun changement des constantes internes 170319 de S8 et 220319 de P22. Les graines des partitions externes n'entrent jamais dans les variables.
3. Contrôle préalable sur le **premier pli déjà utilisé de 220319**, après autorisation d'entraîner et avant toute ouverture des réserves. Reproduire S8, P22 partagé et S9 à partir de leurs composants. Vérifier l'indice, le nombre de lignes et l'écart maximal aux archives, tolérance absolue 10⁻⁸. Vérifier que la suppression des cibles des requêtes ne change aucune entrée calculée. Écarter les messages et leurs dérivés avant toute construction de variable. Bloquer en cas d'écart, documenter le motif, corriger sur développement uniquement et renouveler le gel. Ce contrôle ne contribue pas au résultat.

### Exécution future sous autorisation explicite

- Utiliser les deux partitions réservées uniquement si les deux sont autorisées ensemble. Appliquer KFold mélangé à cinq plis sur l'ordre officiel, une fois par graine réservée. Chaque répétition donne 4 000 lignes en apprentissage et 1 000 en validation, sans stratification sur Y. Ne pas choisir les plis d'après leur composition. Vérifier les indices disjoints et une prédiction par annonce par répétition.
- Pour isoler la variabilité due au découpage et reproduire la convention de l'[entraînement final](../submission9/manifest.json), passer **l'indice interne 1** à chaque recette, pour tous les ajustements externes. Conserver séparément le numéro réel de pli pour l'alignement et les statistiques. C'est un choix de protocole. En développement historique, les indices 1 à 5 faisaient aussi varier les graines internes. Les deux expériences n'estiment donc pas exactement la même variabilité.
- Réestimer à l'intérieur de chaque train toutes les références, catégories, imputations, écarts de prix, composantes Ridge et corrections imbriquées. Recalculer P22 partagé sur tous les statuts. Masquer la cible externe avant les appels. Aucun test.csv, aucune OOF de développement comme entrée, aucune reconstruction d'une cible test.
- S8 = 0,50 branche A/B + 0,25 historique + 0,25 diversifiée. S9 = 0,75 S8 + 0,25 P22 partagé. Les deux candidats utilisent exactement la même sortie S8. La règle zéro des prix fermes appartient à S8. Ne pas la réappliquer après l'ajout de P22. Aucun alpha adaptatif, aucune moyenne de prédictions entre répétitions.
- Sauvegarder par bloc les identifiants, indices, sorties des trois branches, S8, P22, S9, paramètres et empreintes. Vérifier les valeurs finies, les bornes, les deux identités et la couverture. Ne révéler aucun score, même partiel, avant la clôture des dix blocs. Une interruption technique permet seulement une reprise à paramètres identiques. Toute modification motivée par un résultat rendrait la confirmation exploratoire.

### Analyse et décision fixées à l'avance

Pour chaque répétition r et annonce i, calculer

    d_ir = |Y_i − S8_ir| − |Y_i − S9_ir|
    d_i  = (d_i1 + d_i2) / 2
    G    = moyenne des 5 000 d_i

G positif favorise S9. Publier les deux MAE par répétition, les deux gains, G, les dix gains par pli, le retrait d'un pli à la fois et les 16 cellules descriptives. Ne pas traiter les 10 000 pertes comme indépendantes. Ne pas calculer la MAE d'une moyenne de prédictions entre répétitions, qui évaluerait un autre modèle.

Sur les 5 000 différences moyennes, rééchantillonner avec remise des vendeurs entiers, puis séparément des couples marque-modèle entiers. Pour chaque regroupement, 20 000 tirages, générateur NumPy default_rng de graine 390101 puis 390102. À chaque tirage, diviser la somme des différences par le nombre d'annonces tirées. Calculer les bornes inférieures aux quantiles 2,5 % pour ces deux lectures du même contraste, avec correction unilatérale de Bonferroni à 5 %. Elles décrivent la stabilité conditionnelle des sorties figées. Elles ne couvrent pas toute la variance du réentraînement ou de la sélection historique. Les deux regroupements sont des analyses de sensibilité et non deux expériences indépendantes.

| Résultat | Conclusion convenue |
|---|---|
| Gain moyen strictement positif dans les deux répétitions et deux bornes inférieures positives | Avantage de S9 reproduit sur les nouveaux découpages. Mentionner séparément si G atteint le repère pratique de 0,03. |
| Les deux gains sont négatifs | L'avantage de S9 ne se reproduit pas. Ne conclure à une supériorité de S8 qu'avec une analyse distincte justifiée. |
| Toute autre situation, ou répétition incomplète | Conclusion incertaine. Ne rechercher ni un poids ni une nouvelle graine sur les réserves. |

Le nombre de plis gagnés reste publié. Le vote 4/5 n'est pas une seconde mesure indépendante de la MAE. Cette confirmation ne déclenche ni changement de soumission, ni envoi, ni ajustement des recettes.

**Coût indicatif futur.** Le [journal de P22](../campagne_p22/run_info.json) indique environ 871 s pour sa campagne de cinq plis avec ses contrôles et ses deux variantes. Prévoir à titre indicatif 30 à 45 minutes pour le contrôle et les dix blocs de la recette partagée, selon la machine. Ce budget est distinct des 15 minutes du présent audit. Aucun calcul de ce protocole n'a été engagé.
