# Questions pour le prochain audit stratégique

## Priorité proposée

1. Examiner la stabilité du mélange réellement soumis, 75 % S8 et 25 % P22 partagé, sur une confirmation indépendante autorisée. Le mélange 50/25/25 évalué en développement diffère de la composition effective du modèle final.
2. Vérifier si une amélioration de la calibration des masses à 0 et 0,3 % ou de la distribution de queue est plausible à partir des OOF archivées. P22 est complémentaire à S8, mais sa variante seule n’a pas franchi les critères de sélection.
3. Examiner les erreurs des négociables anciens sans kilométrage et des particuliers. Les gains de P26 sur ces segments restent descriptifs. Chercher une hypothèse nouvelle avec des variables autorisées et une validation imbriquée.
4. Vérifier l’incidence de l’ancienne comparaison à `professional` sur les branches historiques. Une éventuelle correction exige une ablation séparée, sans modifier S9.
5. Proposer un protocole de sélection et une règle d’arrêt avant tout nouvel entraînement. Préserver 8173 et 9029 jusqu’à autorisation explicite.

## Pistes à ne pas répéter sans justification nouvelle

Imputation ponctuelle ou bayésienne du kilométrage, modèles locaux, factorisation rang 2, modèle conjoint P13, mélange paramétrique P14, correction par paires P18, effet d’absence de km P19, noyau Nyström P20-C, boosting lissé P24 et simple réglage de capacité/Ridge P25. Consulter les rapports avant de proposer une variante.

## Cadre

Utiliser uniquement les données officielles. Aucun modèle préentraîné ni enrichissement externe. Exclure `n_messages` des prédicteurs. Ne pas optimiser sur le score public Kaggle. Ne lancer ni entraînement, ni confirmation, ni soumission sans nouvelle autorisation. Aucune opération Git.
