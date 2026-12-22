# P57 · Prédictibilité du signe des résidus de S11

## Préenregistrement

P5 et P51 décrivaient les erreurs et leurs dépendances, P15 testait une politique de correction, P53 une correction spatiale et P55 une régression de résidus. P57 teste directement la prédiction de leur signe avec deux classifieurs, sans modifier ni corriger S11.

Résidu = remise observée − S11. Trois classes, négatif < −10⁻⁶, nul en valeur absolue ≤ 10⁻⁶, positif > 10⁻⁶. Les masses de la cible à 0 et 0,3 % sont décrites séparément. L’AUC principale oppose positif à négatif parmi les résidus non nuls, avec score p(positif)/(p(positif)+p(négatif)). Rapporter aussi les AUC un contre tous, le Brier multiclasse et la calibration.

Deux protocoles externes de cinq plis, KFold mélangé 220319 et GroupKFold par vendeur. Pour les plis aléatoires, réutiliser la calibration interne P53 dont le modèle S11 n’a vu ni ses cibles ni celles du pli externe. Pour les plis groupés, réserver 25 % des groupes du train externe avec GroupShuffleSplit, graine 570057 + numéro de pli. Reconstruire S11 sur le reste pour prédire cette calibration et sur tout le train externe pour prédire la validation externe. Aucun résidu global OOF n’est utilisé pour entraîner le classifieur.

Les variables comprennent les caractéristiques officielles disponibles, les indicateurs de manque, le prix relatif hiérarchique calculé sur le seul train interne et la prédiction S11 correspondante. Identifiants exclus des prédicteurs, `n_messages` exclu. Prétraitement ajusté uniquement sur la calibration interne. Régression logistique L2 C=1 et GBM histogramme à profondeur 3, 7 feuilles, 120 itérations, taux 0,05, minimum 40, L2=5. Paramètres figés.

Évaluer globalement et sur les 492 anciens négociables sans km. AUC conditionnelle, AUC un contre tous, Brier, classes et calibration par classes de probabilité. Intervalles AUC bootstrap par vendeur 1 000 tirages, conditionnels aux prédictions. Importance exploratoire par permutation de familles dans chaque validation externe. Une AUC > 0,53 sur au moins quatre plis sur cinq et un IC groupé entièrement au-dessus de 0,5 constituent un signal stable pour un protocole. Rapporter aussi les résultats négatifs et les plis incomplets. Aucun résultat ne prouve un plancher théorique.

Budget total maximal 1 200 s. Traiter d’abord les plis aléatoires réutilisables, puis les plis groupés avec délai d’arrêt strict. Sauvegarder chaque pli. Aucun ajustement après lecture des résultats. Les partitions réservées 8173 et 9029 restent exclues.
