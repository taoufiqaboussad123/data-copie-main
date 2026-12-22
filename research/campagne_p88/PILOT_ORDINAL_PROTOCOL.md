# P88 — Préenregistrement du pilote ordinal partagé

Question : un modèle cumulatif à seuils partagés peut-il fournir une CDF conditionnelle dont la médiane bat T4 ? Ceci diffère de P22, qui estimait séparément P(Y=0), P(Y≤0,3|Y>0) puis neuf quantiles de queue, et de T3, qui calibre une distribution issue de ces quantiles.

- Données : train officiel 5 000; plis externes KFold de la graine 84471613, indices issus de l’archive P83-quater. Cinq plis, 1 000 lignes chacune.
- Entrées : features originales hors `id`, `discount`, `n_messages` et `seller_id`; seuil encodé comme catégorie. Variables catégorielles encodées OneHot avec minimum 15 annonces d’apprentissage; numériques imputées/mises à l’échelle dans le train externe.
- Cible long format : `1[y≤t]`. Une régression logistique L2 (`alpha=10`, équivalent à `C=0,1` dans l’API précédente) unique est ajustée sur les lignes du train externe répétées aux seuils. Les coefficients des features sont partagés et chaque niveau de seuil dispose d’un intercept. Les seuils sans variation de cible dans ce pli sont retirés de l’ajustement et leur CDF fixée à 0 ou 1 selon le support.
- Seuils figés dans `ordinal_pilot_config.json` : grille dense autour de 0/0,3 et de la médiane habituelle, puis plus espacée dans la queue jusqu’à 40.
- Monotonie : maximum cumulatif des probabilités sur les seuils, sans calibration ajustée sur l’externe.
- Médiane : 0 si F(0)≥0,5; 0,3 si F(0)<0,5≤F(0,3); sinon interpolation linéaire au premier franchissement de 0,5.
- Paramètres logistiques, pénalité, fréquence minimale OHE, itérations et seeds des cinq plis fixés dans le JSON; aucune sélection ni early stopping sur les cibles externes.
- Comparaison principale : MAE candidate contre T4 archivé sur chaque pli; différence appariée par annonce et IC bootstrap par vendeur, conditionnel aux prédictions.
- Diagnostics secondaires : monotonie, MAE par pli, CRPS approximatif par intégration trapézoïdale de la CDF sur la grille, Brier moyen aux seuils.
- Règle d’arrêt : si le gain moyen est <0,02 ou change fortement de signe entre plis, arrêter sans deuxième seed ni réglage.

Ce pilote est exploratoire : une seule graine P83 est utilisée et les observations sont celles déjà explorées. Aucun test Kaggle ni cible test n’est consulté.
