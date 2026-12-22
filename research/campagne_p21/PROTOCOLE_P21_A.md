# P21-A · complémentarité de P20-A et P20-D

## Phase 1, diagnostic des prédictions archivées

Utiliser les cinq plis 170319 et le fichier officiel `train.csv`. P20-A désigne ici **S5 avec A et B séparés**. P20-D désigne le mélange 50/50 des deux S5 de P20-D. Les cinq prédictions fixées sont P12, P20-A, P20-D, la moyenne 50/50 de P20-A et P20-D, et la moyenne à tiers de P12, P20-A et P20-D. Aucun poids ne sera ajusté.

Les archives stockent des indices de ligne plutôt que les identifiants. Vérifier le SHA-256 du train déclaré dans les deux manifestes, les indices uniques couvrant le train, les plis reconstruits par KFold et la parité des témoins S5/P12 communs. Reconstituer les identifiants à partir du train officiel. Vérifier aussi l’identité des moyennes P12 et P20-D.

Mesurer MAE globale et par pli, gains appariés, corrélations des résidus et des pertes, signes opposés, écarts de prédiction et segments définis avant analyse. Calculer 5 000 tirages de vendeurs entiers, graine 200323. Les intervalles simultanés max-|t| couvrent les dix comparaisons par paires entre les cinq configurations. Les segments restent descriptifs. Le bootstrap conditionne sur les prédictions archivées et ne corrige pas la réutilisation historique des plis.

Budget maximal de phase 1 de 5 minutes. Aucun entraînement. Aucun accès aux partitions réservées 8173/9029.

## Phase 2, proposition sans entraînement

Tester S5 avec A et B séparés et toutes ses partitions internes diversifiées. Reprendre le décalage de graines 1 000 003 de P20-D pour les partitions du prix de marché, du Ridge et du correcteur, y compris les sous-plis. Garder les graines des estimateurs, la cible nette historique, les hyperparamètres et les variables A/B fixes. Recalculer les auxiliaires dans chaque apprentissage interne. Vérifier sur un pli la parité du chemin sans décalage avec P20-A avant toute comparaison.

Comparer sur les cinq plis 170319 le témoin P20-A archivé, la nouvelle version, leur moyenne fixe 50/50 et P12. Utiliser des intervalles appariés par vendeur avec correction simultanée des comparaisons. Le seuil de poursuite reste un gain d’au moins 0,03 point contre P12, sur au moins quatre plis avec borne basse simultanée positive. Les comparaisons à P20-A isolent l’effet des partitions.

Coût estimé de 4 à 8 minutes, avec plafond de 20 minutes. P20-D a pris 205 s pour une version S5 sur cinq plis et un contrôle. Les composantes séparées ajoutent des ajustements Ridge. Aucun entraînement de phase 2 avant autorisation explicite. Préserver S7, P12 et toutes les archives.
