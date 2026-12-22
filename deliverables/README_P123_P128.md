# Checkpoint P123–P128 — 20 décembre 2026

## Décision
Aucun nouveau candidat approuvé. P104 TRANSDUCTIVE reste la référence historique (OOF 2.62802395; score public 2.67968 et rang 5 d'après dernière capture utilisateur; leader 2.32290). P116 pool reste la référence vendeur-disjoint (2.975849 sur les 5 plis; **3.029881** pour les deux pilotes fixes 1 et 3, 2205 annonces). Ne pas comparer directement la MAE groupée à la MAE P104 historique. Tous les nouveaux modèles utilisent uniquement les covariables officielles autorisées, les labels de la référence et les CDF P110 internes réellement OOF, lorsqu'applicable. Pas de test ni soumission. Les expériences et hyperparamètres étant réitérés sur les mêmes pilotes, les intervalles conditionnels par vendeur ne constituent pas une confirmation indépendante.

## Résultats
Sur les 2 plis (2205 annonces), gain = MAE contrôle - MAE candidat. Les fichiers RESULTS donnent aussi le détail par pli et sous-population. Chaque expérience contient PROTOCOL.md pré-fit.

| Expérience | Variante | MAE | Gain vs P116 pool | IC conditionnel 95% |
|---|---|---:|---:|---|
| P123 | Prix de marché conditionnel par régime, pool | 3.039514 | -.009633 | [-.034035,.018550] |
| P123 | Route prioritaire négociable km connu | 3.039939 | -.010058 | [-.027501,.008617] |
| P124 | Kernel de résidus CDF, avec marché, pool | 3.090967 | -.061086 | [-.104997,-.021248] |
| P124 | Route prioritaire | 3.073387 | -.043506 | [-.071741,-.017758] |
| P125 | Réseau monotone contexte, pool | 3.053735 | -.023854 | [-.097393,.035890] |
| P125 | Réseau + marché, pool | 3.179997 | -.150116 | [-.257077,-.058813] |
| P126 | Catégories natives, pool | 3.094949 | -.065067 | [-.116578,-.023230] |
| P126 | Catégories + technique, pool | 3.103491 | -.073610 | [-.119901,-.035926] |
| P128 | Prix net conditionnel, 25% CDF pool | 3.126751 | -.096870 | [-.153877,-.050751] |
| P128 | Contrôle voisins cible brute, 25% pool | 3.117135 | -.087254 | [-.140379,-.044555] |

- P123: 34 features économiques calculées sans remise ni ID, comparables de vendeur différent. Standalone gain .011943 [−.049977,.084945] vs P116 standalone, mais pertes en pool et sous-population cible.
- P124: KRR multi-sorties de résidus CDF, alpha 5, base P110 recalibrée honnêtement sur référence interne (rejeu a/b max 1.79e-12). Projection isotone; pas d'amélioration. Petit apport marché dans KRR vs KRR de contexte (+.002459), non robuste.
- P125: réseau monotone 32/16 from scratch, BCE+Brier, code NumPy gradients vérifiés à <5e-12; pas d'arrêt sur pli externe. Plus faible perte d'entraînement avec marché mais MAE externe nettement plus faible en performance (surapprentissage probable), pas de gain.
- P126: catégories natives HGB, vocabulaire ref-only, catégories rares regroupées. L'ajout des catégories/variables techniques dégrade la MAE; ce résultat ne prouve pas que les catégories sont inutiles à tous les modèles.
- P128: distribution empirique du prix net ajusté, slope prix shrinké vers 1, contrôle apparié même voisins même poids et cible brute. Direct 4.443770 vs 4.365150; meilleure directe uniquement sur négociable km connu (+.084987 vs contrôle direct, mais bien moins bonne que P116). Pool perd sur les deux plis. Le modèle n'est pas un estimateur causal du prix de marché.

## P127 — Oracle descriptif de calibration
Deux seeds OOF P104T complets, 10000 lignes répétées, 5000 annonces uniques. Dans des cellules prédéfinies, choisir a posteriori l'offset de médiane des résidus avec les vraies cibles (cellules <30 annonces uniques non modifiées). Réduction globale de MAE : régime .000233; régime+prédiction .006272; +âge .011102; +prix .011557. Même la correction label-informée la plus fine étudiée est loin de l'écart public .35678. Ce n'est pas un score OOF valide d'un nouveau modèle ni une borne sur toutes les architectures possibles; il mesure la marge descriptive de cette famille restreinte. Ne pas construire une soumission avec les offsets oracle. Pour la priorité négociables km connu, oracle régime+prédiction+prix gain local .016953 (.010714 contribution globale).

## Reproduction
Archive incrémentale, à extraire à la racine de la **copie** du dépôt qui contient les résultats P92–P122. Elle ne contient pas les anciens caches ni la totalité du dépôt. Python avec numpy, pandas, scipy, scikit-learn. Les versions installées sont dans environment.json. Aucun CatBoost/LightGBM/Torch local. Pas de changement des artefacts historiques.
```powershell
python p123_work/run.py 1 3
python p124_work/run.py 1 3
python p125_work/run.py 1 3
python p126_work/run.py 1 3
python p127_work/calibration_budget.py
python p128_work/run.py 1 3
python p123_work/summarize.py 123 124 125 126 128
```
Tous les scripts, OOF, CDF, diagnostics et protocoles pilotes sont présents. Rejouer peut remplacer les fichiers de cette campagne; travailler sur une copie.

## Prochaine direction (P129, non exécutée)
Ne plus multiplier les corrections de P104. Tester un véritable nouveau modèle de base avec une architecture supervisée multi-tâches, entraînée de zéro à partir des colonnes autorisées (estimation jointe de la dispersion conditionnelle de la remise et des variables économiques observables, avec masquage des variables auxiliaires pour éviter l'identité triviale), et comparer à P104 sur ses partitions historiques ainsi qu'au contrôle groupé. Vérifier les dépendances et les règles de concours avant usage de tout autre feature; pas de modèle préentraîné ni d'identifiant comme prédicteur. Priorité parallèle: la reconstruction des CDF historiques P83 ou l'obtention de prédictions internes réellement imbriquées du champion; la parité P91 n'a pas été rétablie ici. Ne pas annoncer une amélioration avant le benchmark. Le leader n'est pas une preuve que les mêmes règles et informations garantissent un gain équivalent pour nous. 
