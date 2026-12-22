# P81-bis — Pilote sur un pli

Pli externe 1 de KFold(5, shuffle=True, random_state=220319). T0 et T1 sont S11 et T4/S12 de P83-ter, avec les mêmes indices. T2 est un modèle additif de rang 0, T3 une FM de rang 2. T4 = 75 % S12 + 25 % T3. Aucun rang 4.

Variables communes à T2 et T3, marque, modèle, version, ville, type de vendeur, tranche d’année de quatre ans, indicateur de km manquant, prix ferme, 16 équipements, log-prix, année, log-km et écart de log-prix à une référence hiérarchique. Cette référence utilise les moyennes régularisées globales, marque, marque–modèle et marque–modèle–tranche, avec poids 30/20/10. Pour les lignes d’apprentissage, la ligne courante est retirée des sommes. Aucune remise n’entre dans cette référence. Les unités de prix suivent la convention historique.

Les catégories de moins de dix lignes sont regroupées dans chaque apprentissage, avec une catégorie d’absence et un repli pour l’inconnu. Les échelles numériques sont apprises sur le train et bornées à ±5 écarts-types. Exclure id, seller_id, n_messages et ses dérivés.

Perte absolue sur Y/10 avec pénalité L2 = 0,01 sur les coefficients et facteurs, intercept libre. Adam sur le sous-gradient exact, pas 0,02, au plus 300 époques. Trois sous-plis KFold de graine 810021 choisissent l’époque parmi 10/25/50/100/200/300 par MAE interne moyenne, séparément pour T2 et T3. En cas d’égalité, choisir l’époque la plus précoce. Réajuster sur le train externe. Initialisations T3 810022 et 810023, la seconde utilise l’époque sélectionnée par la première pour mesurer la sensibilité. Aucun choix sur le pli externe.

Mesurer MAE, différences appariées et bootstrap par vendeur à 5 000 tirages, segments rares et inconnus définis par le train externe, segment ancien négociable sans km, corrélations des résidus. Intervalles descriptifs du seul pli. Contrôle du gradient avant calcul. Budget 600 s, arrêt du processus après 560 s, affinité au plus 50 %.
