# P114 — Exact replay of two retained P103T/P104T specialists, fresh CDF ablation
20 décembre 2026. Aucune soumission.
P113 a amélioré un calibrateur ordinal faible, pas P104. P114 reconstruit les DEUX branches réellement utilisées dans le meilleur modèle P104T (les experts P103T pour dealer négociable et privé négociable km connu); les autres composants sont gelés. Les actions du dernier étage P104 étaient entraînées sur P103 inductif: elles ne changent pas quand les experts transductifs sont refittés. Les recettes de blend/routage restent identiques.
## Parité
Les deux experts refittés sur les features historiques et alignement des ancres P100 reproduisent les archives au maximum 7.11e-15 (variation dealer), 3.55e-15 (manifold privé). Réimplémentation LAD privée sans ajout identique. Recomposition P103T, P104T et P104T avec les deux experts refittés max 7.11e-15 sur les deux plis, respect du seuil 1e-8. Les caches P83/T4 et le reste de P104 ne sont PAS intégralement réentraînés; la parité historique de P83 demeure non résolue.
## Expérience
Importer les 3 vraies prédictions internes seller-disjoint P110 pour chacune des 4000 références historiques de chaque seed, ordonnées selon les archives. Logits des masses, quantiles de queue, médiane/désaccord avec ancre P100, rangs CDF à trois seuils définis par l'ancre, interactions régimes. Standardisation en référence seule. Bloc fixé 0.65, interactions .25, ajouté à la matrice de chacun des deux modèles réentraînés au même objectif. Les références P110 sont de véritables prédictions OOF, sans calibration cible supplémentaire dans ce bloc. Les caches historiques d'autres features ne sont pas entièrement imbriqués; ancres de référence approximatives. Héritage des covariables officielles test par graph/manifold P103T (uniquement licite si le règlement autorise la transduction). Aucun nouveau test.
| Variante | MAE (2 pilotes) | Gain P104T |
|---|---:|---:|
| P104T | 2.6003244594 | 0 |
| dealer_only | 2.6002108 | +0.000114 |
| private_only | 2.600793 | -0.000469 |
| both (primaire) | 2.6006794 | -0.000355 |
Both: IC conditionnel vendeur [-0.003632,0.002855], 0/2 gagnés. Gain max requis >=.03, positif deux seeds et IC bas >0: échec, arrêt. Dealer seul améliore l'expert sur sa population de .0125, mais le gain final est négligeable.
2 000 occurrences (1 799 annonces uniques), historique réutilisé, outer seller overlap. Bootstrap après moyenne des gains par annonce, puis tirage vendeur. Les comparaisons ne sont pas confirmatoires. 
