# P122 — Mixture of experts: routage conditionnel CDF
20 décembre 2026.

Deux plis externes groupés P106 (1,3; 2205 annonces). Les CDF P106 hurdle/censuré, P116, P119, P120 ont été ajustées sans les labels de ces plis. Un second niveau de GroupKFold(5) **dans chaque pli externe** sépare ses vendeurs pour entraîner/tester le gate. Aucun label du sous-pli de validation n'entre dans le fit du gate, ni dans les modèles de base de ce pli externe. Le but est une **estimation exploratoire de la routabilité**, pas une validation d'un pipeline déployable: pour une soumission il faudrait des prédictions CDF internes honnêtes de tous les experts du gate. Les architectures et hyperparamètres ont de plus été étudiés sur les mêmes données, pas un holdout vierge.

Softmax 6 composantes : P116 pool, P116 standalone, P119, P120, P106 hurdle, P106 censuré. Prior fixé .65,.10,.10,.05,.05,.05. Gate conditionnel à prix ferme, vendeur, manquant km, âge, prix/km, atomes et médianes prédits. Poids convexes par observation, régression logit pénalisée et optimisation de la perte MAE seuil-lissée + 0.25 CRPS (grille fixe). Comparaison gate constant (même objectif et prior) et P116 pool d'origine. Les 20 optimisations convergent (10 x 2); grille monotone; aucune soumission.

| Modèle | MAE pilote | Gain vs P116 pool | IC vendeur |
|---|---:|---:|---:|
| P116 pool | 3.029881 | 0 | - |
| Gate conditionnel | 3.027476 | +.002405 | [-.027083,.029360] |
| Gate constant | 3.020810 | +.009071 | [-.002340,.022392] |

Le gate conditionnel est inférieur au gate constant et perd sur le pli 1. Gate constant perd également légèrement sur pli 1. Aucun candidat ne franchit .03 et IC positif. Ne pas promouvoir. Une simple sélection flexible entre les experts actuels n'est pas un saut démontré.
