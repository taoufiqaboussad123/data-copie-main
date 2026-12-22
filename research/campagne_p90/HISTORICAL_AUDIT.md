# P90 — Audit historique de nouveauté

## Conclusion préalable

La famille « voisinage local / distribution par feuilles » n'est pas nouvelle dans le dépôt. Plusieurs approches ont été exécutées, certaines avec validation imbriquée, et des voisinages géographiques ont eu des gains confirmés contre les références de leur époque. La nouveauté P90 est étroite : apprentissage d'une métrique diagonale non négative à partir des différences continues de cible, optimisation de cette métrique pour la médiane locale, et proximité d'arbres honnête sur les caractéristiques complètes. Ni KNN brut, QRF standard, noyau RBF générique, correction géographique ni médiane résiduelle simple ne seront relancés.

| Campagne | Approche documentée | Résultat / statut historique | Différence qui resterait nouvelle en P90 |
|---|---|---|---|
| P0-P6 / HANDOVER | KNN et comparables génériques; historique des corrections | Explicitement classés parmi les pistes écartées; modèles directs à plusieurs reprises derrière la baseline | Aucune répétition KNN direct avec même distance fixe |
| P7 | Densité de marché et métriques de comparables; médiane pondérée locale à rayon du 20e/50e voisin | Écran deux plis : médiane k=20 : 5,035/4,742; k=50 : 4,793/4,501 contre baseline moyenne 3,074; gains de densité 0,01704 instables | P7 ne pondérait pas la distance selon les différences de cibles; ses voisins étaient définis par règles véhicule/prix/ville fixées |
| P8 | QRF : cooccurrence en feuilles de RandomForest, poids normalisés par feuille, médiane pondérée; 250 arbres, leaf=12 | Deux plis uniquement; MAE 3,55640 contre 3,07433, perte de 0,48207. Méthode proche de la QRF standard | Ne pas répéter QRF standard. P90-A ne s'envisage qu'en arbre « honest » : échantillons de structure séparés des observations dont les cibles forment la CDF de feuille |
| P18 | Modèle de différences de cible entre paires techniques, Ridge pondérée | 3,17365 contre 3,15903; gain -0,01462, couverture >=3 vendeurs seulement 3,6 % | P18 apprend un delta additif et un ancrage, pas une métrique locale multidimensionnelle |
| P20-C | Régression quantile sur noyau RBF/Nyström | 3,49269 contre P12 3,19155, perte 0,30114, 0/5 plis; mélange perd aussi 0,08591 | Pas de reprise du même noyau; P90 emploie un CDF empirique pondéré, voisinage adaptatif et métrique apprise |
| P37 | SVR RBF et rapport économique; sélection de C/gamma dans les plis internes | RBF : 3,48912 vs S9 3,09992, 0/5 plis; B linéaire 3,61496 | Gamma global RBF n'est pas une métrique diagonale supervisée; aucune CDF/médiane pondérée locale |
| P43-P46 | Proximité géographique, moyenne locale, puis voisinage adaptatif avec exclusion du vendeur | P44 gagne ~0,10 sur S9 sur confirmations historiques; P45 ajoute 0,01470 sur P44; P46 confirme +0,01190/+0,01056 sur P44 avec IC bas proches de zéro | Signal géographique réel, déjà utilisé par S11/T4. P90 n'ajoute aucune règle géographique manuelle; il teste un espace complet appris, autonome contre T4 actuel |
| P47-P49, P51 | Combinaisons prix/âge/catégorie, zones, densité et sensibilité | Prix/âge perd ~0,074; vendeur/km gagne seulement 0,00393 incertain; zones/densité gagnent ~0,0035-0,0038 sur S11 | Pas de nouvelles zones ni corrections par segment; seulement distances/features apprises |
| P53 | Correction médiane locale des résidus S11, résidus cross-fittés en 3 sous-plis et voisins géographiques | 2,98868 contre 2,99084, gain 0,00216; IC [-0,01019; +0,01553], non stable | Ne pas répéter la médiane de résidus géographique; la correction P90 éventuelle doit utiliser un T4 exact imbriqué, indisponible actuellement |
| P54 | Distribution locale empirique et transport de rang, voisinage ville/vendeur | 3,01161 contre S11 2,99084, perte 0,02077; médiane locale seule 4,912 sur négociables | Même idée de CDF locale déjà testée avec distance géographique fixe; P90-A/C n'est justifiée que par distance multivariée/apprise |
| P63/P63-A | Embeddings appris de zéro proposés; FT-Transformer testé | P63 initialement plan seul; P63-A pilote FT-Transformer perd ~0,874 sur un pli | Siamese/embeddings ne seront pas lancés, sauf signal simple mesurable préalable |
| P81/P81-bis | Factorisation de faible rang des catégories | Pilote rang 2 : 4,047 contre 3,144 de S12 sur un pli; mélange perd 0,128 | Facteurs d'interaction catégorielle ne sont pas métrique de voisinage; pas de reprise FM |
| P88 | Oracle, mélange, gate; corrélation des erreurs | Mix global <0,001; gate moins de 0,02 et incertain | P90 est autonome et ses voisins utilisent uniquement des cibles du train externe |
| P89 | Symbolique quadratique (v2) et audit du processus générateur | 4,52166 vs T4 2,94481; rejetée. Deux seeds P83 sont mêmes lignes | Aucun recouvrement de famille directe; les features prix/âge/km restent de simples axes de référence |

## Siamese, embeddings et forêts quantiles

La recherche textuelle sur l'historique consultable n'a pas trouvé d'expérience Siamese ou de modèle contrastif apprenant une distance. P8 décrit les MLP/embeddings comme non sélectionnés, et P63 est un plan attention/croisements; son FT-Transformer P63-A perd nettement. Ces architectures ne sont pas lancées. Le rôle du QRF est clair : P8 a déjà exécuté l'équivalent de la distribution forestière empirique sur deux plis. P90 ne répétera pas cette QRF; un arbre honnête est une ablation scientifique distincte, pas une QRF standard rebaptisée.

## Décision de nouveauté

P90 est défendable uniquement comme test de métrique supervisée / distribution conditionnelle dans des espaces multivariés, avec leave-seller-out et médiane pondérée. Compte tenu des précédents P7/P8/P20/P37/P43-P54, l'a priori de gain est faible. L'objectif supérieur à 0,05 est une cible de décision, pas une attente statistique. Toute conclusion sera exploratoire : les plis P83 et 220319 ont déjà été réutilisés, et aucun échantillon de confirmation indépendant n'est identifié.
