# P120 — Factorisation des atomes et de la queue
20 décembre 2026.
Même protocole groupé (plis 1,3), P110 brut interne/externe, contexte P116. Deux HGB conditionnels apprennent P(Y=0|X), P(Y=.3|Y>0,X); un modèle ordinal monotone séparé apprend la CDF de Y>.3 à partir des rangs de queue P110 et des seuils absolus. Pondération près du quantile médian conditionnel dérivé des masses P110 brutes (aucune cible externe), 180 itérations pour la queue. Reconstruction de la CDF par produit conditionnel, monotonicité et support vérifiés.

| Comparaison | Contrôle | Nouveau | Gain |
|---|---:|---:|---:|
| Standalone | 3.070329 | 3.063477 | +.006852 |
| Pool P106/expert | 3.029881 | 3.066913 | -.037031 |
| Pool P106/expert/P116 (50/25/25) | 3.029881 | 3.043305 | -.013424 |

Les pools perdent sur les deux plis. Pas d'extension, pas de transfert ni de soumission. P116 reste le benchmark groupé.
