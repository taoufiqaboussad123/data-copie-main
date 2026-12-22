# P97 — Arbre de modèles et routage conditionnel vers un expert géographique

## Résultat retenu (exécuté)
| Modèle | Seed 84471613 | Seed 84471614 | Moyenne des MAE |
|---|---:|---:|---:|
| T4 | 2.944805 | 2.954446 | 2.949625 |
| P96 | 2.720162 | 2.749777 | 2.734970 |
| P97 | 2.710195 | 2.740813 | 2.725504 |

Gain 0.009466 (0.35 %) par rapport à P96, 0.224121 (7.60 %) par rapport à T4. 8/10 plis gagnés. Bootstrap vendeur apparié sur les 5 000 gains moyens des deux seeds, IC95 conditionnel [0.0020075 ; 0.0175931]. Les deux seeds partagent les cibles et ne constituent pas deux échantillons indépendants. Les IC ne corrigent pas la sélection de variantes, seuils et poids sur les mêmes OOF. Aucun score Kaggle.

## Expert géographique

Régression de distribution par noyaux : y <= seuil aux 19 seuils de CUTS, ridge multi-sortie sur matrice de Gram, projection CDF monotone puis inversion à 0.5 (masses exactes 0 et 0.3). Le noyau mélange des échelles RBF sur profils économiques C/M qui sont calculés OOF par rapport aux lignes de référence au sein des 4 000 observations historiques, groupes sémantiques de variables, caractéristiques brutes standardisées, catégories one-hot et géographie (même ville / distance locale), avec interaction par type vendeur, prix ferme et absence de km. Régularisation 0.8. L'ancrage externe est 50% T4 + 50% P96, en déplaçant les trois premières prédictions du profil C. Les identifiants et n_messages ne sont pas des prédicteurs.

Règle sélectionnée : si vendeur particulier ET prix négociable, 75% P96 + 25% médiane de l'expert géographique, sinon conserver P96. Ce routage FIXE a été sélectionné après inspection des performances sur les mêmes validations. Ce n'est pas un arbre appris ni une confirmation indépendante. Pour les 2 359 particuliers négociables, MAE 3.005828 -> 2.985764 ; autres 2 641, inchangé. Le segment km absent reste particulièrement difficile (MAE 5.140969 -> 5.138632). Les deux plis défavorables : seed1 pli2, seed2 pli5.

## Arbres de modèles explorés sur les dix plis

- Réseau neuronal PMF softmax, deux initialisations, 5 variantes de loss/pondération, 4 ancrages, snapshots à 20/40/60/80 epochs. Un mélange global léger à 15% donne 2.733722 et 7/10 plis ; gain faible. Mélange à 25% : 2.738101, moins bon que P96.
- Distribution par noyaux : 3 familles, 2 ancrages, 3 régularisations, CDF directe ou hurdle et pondération du km. Meilleur mélange global léger 2.732702 (15%, 5/10). Le routage fixe sur particuliers négociables est plus robuste.
- Arbre raw : experts entraînés sur les 3 000 références internes sans les labels du groupe retenu, routage par MAE et poids des experts. Meilleur mélange 2.754380 (0/10).
- Arbre calibré v1 : 2.735795 avec mélange à 15%. Le contrôle du code a révélé que le coût de séparation pouvait bénéficier du terme de pénalisation du parent même lorsque les enfants choisissaient la même action. Cette version est INVALIDÉE pour la conclusion sur l'arbre.
- Arbre calibré v2 corrigé : comparaison du coût absolu réel avant séparation, refuse split si les deux enfants gardent la même action, profondeur 0–3, minleaf 300–500, mélange avec P96. Meilleur résultat 2.737077 (5/10). Non retenu.
- Transfert conservateur des actions vers P96 : seuil de gain avec erreur standard, partition fixe ou arbre, 2 proxies de P96. Meilleur 2.734809, gain négligeable 0.000161 et 5/10 (simple gate privé flexible, sélection exploratoire). Non retenu.

Dans les arbres calibrés, les experts internes sont ajustés à partir des features OOF sur les autres blocs des 4 000 références ; ces features ont pu dépendre des labels du bloc interne tenu à l'écart. L'évaluation du routage sur le pli externe reste sans accès à ses propres cibles lors de l'ajustement de cette branche, mais l'OOF INTERNE de l'arbre calibré n'est pas une validation entièrement imbriquée. Les features P96 héritent du protocole P94/P95 ; les plis externes historiques ne sont pas group-disjoints par vendeur. Aucun gain confirmatoire revendiqué. Ne pas apprendre sur les OOF globales P92–P96 comme si elles étaient indépendantes de tout pli, car les modèles sous-jacents peuvent avoir été entraînés sur d'autres cibles de ce pli.

## Suite recommandée : P98
L'architecture visée est une mixture of experts basée sur les risques, pas une classification du gagnant par observation. Préparer un vrai ensemble d'experts par régime (firm, dealer négociable, privé négociable, km absent) avec features et cibles strictement imbriquées ; ajuster le mélange/route sur une couche indépendante des bases évaluées ; imposer feuilles larges, shrinkage vers P97 et gain minimal. Évaluer une seule règle finale préfixée sur confirmation indépendante si disponible. La restauration exacte de T4 (pilote P96-X) reste non exécutée ; les dépendances historiques manquent. Ne pas promettre 2.60 ou 2.32 sans preuve empirique.

## Candidat test
3 000 lignes ; 1 347 changements >1e-10 vs P96 ; déplacement absolu moyen 0.1321874 ; minimum 0 ; maximum 29.40575. Entraîné sur les 5 000 références OOF et calcul des features test sur les 5 000 références, régime différent du 4 000/1 000 de validation. Format id,discount, IDs et ordre officiels contrôlés, finitude et valeurs dans [0,100]. SHA256 e0a30c6ab84be57f1c2f6c08843ab06c0e39d171725f118cbb2cded51e02cda8. Aucune soumission.
Contrôle de reproductibilité : runner portable réexécuté localement sur dix plis et test, reproduction du candidat et des OOF (voir portable.log).
