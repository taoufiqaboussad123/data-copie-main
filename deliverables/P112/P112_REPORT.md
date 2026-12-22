# P112 — Transfert historique de P110 et correction différentielle
20 décembre 2026 (Casablanca); aucune soumission Kaggle.
## Archive reçue
L'archive utilisateur p110_hist_84471613_1.zip contient LES DEUX dossiers seed 84471613 et 84471614, pli 1 (14 fichiers). CRC valide, SHA-256 260e4c210c6a86c2ecd2aa610bd1c1561c035541d89c2b45f21ac41bbdfadfb6. Contrôles: index, IDs, cibles, P104T, partition P83, 3 sous-plis internes par seed avec absence de chevauchement vendeur, PIT recalculés exactement, CDF et prédictions/replay cohérents. Les plis historiques externes partagent 107 et 112 vendeurs entre train et validation. 2000 occurrences, 1799 annonces distinctes, 201 répétées. Les scores combinés sont la moyenne des deux MAE (1000 occurrences chacune); bootstrap conditionnel par vendeur après moyenne des gains de chaque annonce répétée.
## P110 historique
| Modèle | seed 613 | seed 614 | MAE combinée |
|---|---:|---:|---:|
| P104T | 2.68550677 | 2.51514215 | 2.60032446 |
| P110 frais contextuel | 3.03008025 | 2.88837320 | 2.95922673 |
| P104T + route P110 30% | 2.69406160 | 2.51593681 | 2.60499921 |
P110 route perd les deux pilotes, gain -0.00467475, IC descriptif [-0.024374,0.011596]. Arrêt de cette route, ne pas calculer les huit autres plis dans ce but.
## P112 nouveau protocole (p112_work/PROTOCOL.md)
À l'aide des CDF fraîches et des PIT internes disponibles, reconstruire une distribution locale de rangs (même ville, négociable, rayon .04 degré, au plus 20, exclure le vendeur, 5 pseudo-observations globales). Médiane déterministe de la distribution de rangs uniforme dans les intervalles PIT, comparaison de la convention erronée de l'atome .3 contre sa correction sur les mêmes lois fraîches. Pas une reconstruction P83 exacte.
| Variante | MAE combinée | Gain P104T | IC 95% conditionnel |
|---|---:|---:|---:|
| P104T | 2.60032446 | 0 | |
| atom_delta | 2.60252588 | -0.00220142 | [-0.014388,0.011296] |
| context_delta | 2.62394973 | -0.02362527 | [-0.065927,0.012502] |
| context_minus_local | 2.63586379 | -0.03553933 | [-0.082181,0.003737] |
Correction appliquée à 50% de la différence, négociables seulement. Contrôles frais local mauvais/correct: MAE 2.981387/2.960757. Aucune variante P112 promue. Le poids 0.5 est une approximation inspirée du mélange T4, non un dérivé exact de P104.
## Oracle descriptif, PAS un prédicteur
Sur les 2 000 occurrences, P110 contextuel a erreur absolue strictement inférieure à P104T sur 37.45%; corrélation des résidus signés 0.868658. Si le vrai discount était connu pour choisir le meilleur des deux par observation : MAE 2.139223 vs 2.600324; gain oracle 0.461102. Chez 1470 négociables, gain oracle 0.553588 par occurrence; chez 310 km manquants, gain oracle 0.737659. C'est une borne pour choix binaire parfait a posteriori sur ces occurrences; non réalisable, et nullement une estimation du score test. Aucun apprentissage sur l'oracle.
## Décision
P104T reste le champion connu: OOF historique entier 2.62802395, public 2.67968 d'après le dernier screenshot utilisateur. P110 GroupKFold 3.050149 ne peut pas être directement comparé. P112 n'apporte pas de gain. P113 teste uniquement l'apport de la forme CDF comme variable, pas de nouvelle soumission.
