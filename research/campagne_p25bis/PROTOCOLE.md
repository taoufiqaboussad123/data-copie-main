# P25-bis et P26 — préenregistrement

P25-bis teste uniquement alpha Ridge dans S8, avec 1,5 comme témoin et 0,5, 5 et 15 comme alternatives. Les paramètres, poids et graines de S8 restent fixes. Les plis externes KFold 220319 sont identiques à P22–P25. Les deux plis internes sont KFold mélangé, graine 251000 + pli externe. Pour respecter 20 minutes, la sélection utilise la branche A corrigée, qui pèse 50 % dans S8. Ce substitut peut manquer des interactions avec les deux autres branches. Le choix minimise la MAE interne sur les deux plis, avec priorité à 1,5 puis à l'ordre 0,5, 5, 15 en cas d'égalité.

Dans chaque pli externe, évaluer les quatre alpha prédéfinis avec S8 complet, ainsi que la procédure de sélection interne. Les scores externes ne sélectionnent aucun alpha. Vérifier la parité de 1,5 contre S8 archivé sur chaque pli. Toutes les estimations auxiliaires, encodages et corrections sont reconstruits dans les partitions correspondantes. Mesurer les écarts A/B, l'erreur du log prix net et la MAE finale, par segment dont modèles rares, véhicules anciens et kilométrage absent. Le prix net observé reste un indicateur, sans identification de la valeur intrinsèque.

Budget maximal de calcul 1 200 secondes, arrêt avec sauvegarde des plis terminés. Si les cinq plis ne sont pas terminés, ne pas utiliser P25-bis dans P26.

P26 utilise seulement les OOF archivées alignées par indices et plis. Mélanges fixes prévus avant calcul

- S8 seul
- 50 % S8 et 50 % P22 partagé
- 50 % S8 et 50 % P25 optimisé
- 50 % S8, 25 % P22 partagé et 25 % P25 optimisé
- Trois poids égaux pour S8, P22 partagé et P25 optimisé
- 50 % S8, 25 % P22 partagé et 25 % P25-bis sélectionné si cinq plis valides

Calcul sans entraînement, budget maximal 300 secondes. Comparer chaque mélange à S8 par pertes absolues appariées. Bootstrap par vendeur de 5 000 tirages, graines 260320 pour P26 et 250320 pour P25-bis, intervalles simultanés par correction Bonferroni normale. Pour P25-bis comparer à S8 les trois alpha fixes et la sélection interne. Pour P26 corriger les cinq contrastes au maximum. Critères de candidature gain >= 0,03, au moins quatre plis favorables et borne inférieure corrigée positive. Les plis sont déjà explorés et ne constituent pas une confirmation indépendante.

Exclure les partitions 8173 et 9029. Aucune donnée externe, aucun modèle préentraîné, aucun réseau, envoi Kaggle ou opération Git.

## Amendement de coût avant consultation des scores externes

Le premier pli a coûté 358 secondes. L'évaluation externe des quatre alpha complets serait trop coûteuse. Le passage interrompu est compté pour au plus 420 secondes. La reprise est limitée à 760 secondes.

Pour terminer les cinq plis, la sélection interne porte désormais sur le HGB principal de A sans correcteur, toujours sur deux plis internes. Cette règle est appliquée aussi au premier pli, dont la sélection interne est recalculée. Ses quatre prédictions externes déjà calculées sont réutilisées selon ce choix. Pour les autres plis, seul le candidat sélectionné est entraîné avec S8 complet. Les diagnostics auxiliaires restent disponibles pour chaque alpha. Les MAE externes à alpha fixe ne sont disponibles que sur le premier pli et ne sont pas des scores globaux. Aucun score externe n'a été consulté pour cet amendement.

La seule comparaison globale complète est S8 contre la procédure sélectionnée. La correction de multiplicité P25-bis porte donc sur un contraste. Les résultats fixes du premier pli restent descriptifs.

## Amendement de coût avant consultation des scores externes

Le premier pli a coûté 358 secondes. L'évaluation externe des quatre alpha complets serait trop coûteuse. Conserver ce pli, puis produire sur les quatre autres les seules prédictions du candidat choisi en interne. La sélection reste identique, avec les deux plis internes et la branche A corrigée. Les diagnostics auxiliaires sont calculés pour chaque alpha. Les MAE externes à alpha fixe ne seront disponibles que sur le premier pli et ne seront pas présentées comme des scores globaux. Le passage interrompu est compté pour au plus 420 secondes. Le passage de reprise est limité à 760 secondes.
