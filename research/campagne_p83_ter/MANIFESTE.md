# P83-ter — Manifeste de confirmation exploratoire

Référence de recette [P83-bis](../campagne_p83_bis/PROTOCOLE.md). Pli 1 réutilisé après vérification des indices et des empreintes. Plis 2 à 5 de KFold(5, shuffle=True, random_state=220319).

Paramètres gelés : P22 partagé et ses paramètres historiques, neuf quantiles historiques, interpolation monotone, trois sous-plis KFold de graine 830219 dans chaque train externe, modèles internes de graines 3000+j, PIT de graine 830830. Voisins négociables de même ville et autre vendeur, rayon 0,04°, au plus 20, poids local unitaire et poids global 5. T4 = 0,5 S11 + 0,5 T3. Prix fermes conservés à S11 pour T2/T3/T4, P22 historique pour T1.

T0 S11, T1 P22 brut, T2 calibration globale, T3 calibration locale, T4 mélange. Comparaisons fixées contre T0 pour T1/T2/T3/T4, T3 contre T2, T4 contre mélange 50/50 T0/T2 et T4 contre T3. Intervalles bootstrap vendeur 5 000 tirages, correction Bonferroni pour ces sept contrastes. Contrôle négatif 99 permutations des coordonnées dans chaque ville et pli, sans sélection.

Critère de passage pour T4 contre S11 : gain OOF moyen positif et au moins quatre plis favorables sur cinq. Résultats exploratoires sur des plis déjà consultés historiquement. Budget total du processus 550 secondes, affinité CPU au plus 50 %. Aucun usage des graines 8173/9029.
