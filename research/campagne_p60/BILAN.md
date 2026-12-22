# P60 · snapping probabiliste

## Décision

**Arrêt au contrôle de faisabilité.** Aucun gain de MAE n’a été mesuré. La famille est close pour ce protocole faute de gain robuste démontré avec les archives disponibles. Cela ne prouve pas que toute règle de snapping serait inefficace. S11 reste inchangé.

## Vérifications

L’audit reproductible figure dans `audit.py` et `audit.json`. Sur les 5 000 lignes officielles, 1 787 remises valent 0, 542 valent 0,3 et aucune n’est strictement entre les deux. Les cinq blocs P22 et P29 ont les mêmes indices et leurs probabilités sont identiques exactement. Le mélange S9 reconstruit depuis P22 concorde exactement avec l’archive P45. Les prédictions S11 de P54 concordent avec P45.

P22 prédit P(Y=0) et P(Y≤0,3 | Y>0) et reconstruit une médiane de distribution. La masse à 0,3 se déduit ici par (1−p0)×pm grâce au support observé. P29 réutilise ces probabilités et compare des lois censurées ou tronquées, puis arrondit la médiane au dixième. P60 aurait modifié directement une prédiction S11 proche d’un atome selon un seuil de probabilité. Un arrondi général au dixième et une censure de la distribution ne réalisent pas cette règle.

Les probabilités P22/P29 sont des sorties externes des plis aléatoires. Elles ne constituent pas des probabilités calibrées spécifiquement pour S11. P54 archive des probabilités empiriques locales sur les plis aléatoires, avec des valeurs manquantes hors prix négociables. P57 archive des probabilités du **signe du résidu**, y compris par vendeur, sans probabilités des atomes de la cible.

## Limite méthodologique

Il manque des probabilités des atomes et des prédictions S11 pour les sous-plis internes des deux protocoles, produites sans les cibles du pli externe. Réutiliser les sorties OOF globales pour régler les seuils à l’intérieur d’un pli ferait intervenir les cibles de sa validation dans certains apprentissages. Les sorties externes P22 ne suffisent donc pas à sélectionner la grille sans fuite. Les reconstruire demanderait de nouveaux apprentissages imbriqués, non engagés conformément à la règle d’arrêt.

La grille de neuf couples et la règle prévue sont consignées dans `PROTOCOLE.md`. Aucun couple n’a été évalué ou sélectionné, aucun intervalle de gain n’est disponible. Les partitions réservées n’ont pas été utilisées. Aucun entraînement, aucune soumission Kaggle ni opération Git n’a été effectué.
