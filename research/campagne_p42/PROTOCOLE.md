# P42 · Probabilités de franchissement des seuils

Application de H2 de P35, sans partage par vendeur. Référence S9 fixe, 75 % S8 et 25 % P22, 3,09991967 OOF et 3,01505 public. Aucun envoi prévu.

## Protocole préenregistré

Reprendre les cinq plis 220319. Construire A, B et D avec les fonctions historiques P36 sur chaque train externe, cinq sous-plis pour les valeurs d'apprentissage et moyenne des cinq modèles pour la requête. La requête ne contient pas de cible. Les auxiliaires utilisent seulement les lignes du train externe. Le pilote utilise la subdivision 80/20 du premier train externe, graine 350001. Il sert à vérifier le calcul, le gradient, la convergence et le coût. Les pertes internes restent descriptives.

Modèles sur les négociables uniquement. Matrice X du témoin P36, avec charnières et catégories, normalisée sur le train négociable. V contient A, B, D, M, année, vendeur professionnel, photos, entretien non et absent, A × M et D × M. Standardiser sur le train, retirer les constantes. Aucun identifiant, message ou dérivé dans le nouveau modèle. Les auxiliaires historiques gardent leurs variables autorisées.

Seuils 0, 0,3, 1, …, 40. Pour chaque seuil t, estimer P(Y > t | X). Logit = c_t + Xβ + Vγ_bloc, blocs [0,1[, [1,6[, [6,15[, [15,40]. Minimiser la log-perte pondérée par les cellules des seuils, moyennée par annonce, plus 0,001‖β‖² + 0,01Σ‖γ‖² + 0,00001Σc². Optimisation L-BFGS-B, départ nul, 1 000 itérations au plus, norme infinie du gradient ≤ 10⁻⁵. Vérifier le gradient sur le pilote. Ablation γ = 0. Projection isotone décroissante pondérée par ligne. Médiane 0 si S(0) ≤ 0,5, 0,3 si S(0,3) ≤ 0,5 après franchissement, sinon interpolation du premier passage de 0,5, plafond 40.

Comparer S9, modèle sans γ, modèle complet et mélange 50/50 fixe avec S9 sur négociables. Garder S9 sur les prix fermes. Mesurer MAE, pertes par pli et segment, intégrale des erreurs de seuils sur 3–15, Brier par seuil, croisements avant projection et calibration. Bootstrap apparié par vendeur 10 000 tirages, graine 350035, et par marque–modèle. Bornes basses unilatérales corrigées à 1,25 % pour les deux contrastes principaux et deux regroupements. Le mélange est descriptif. Gain ≥ 0,03, au moins 4/5 plis et bornes positives pour la sélection exploratoire. Le réemploi des plis interdit une conclusion indépendante.

Budget total de 1 500 s, pilote inclus. Arrêt si gradient, convergence ou séparation échouent, ou si la projection de coût avec marge de 20 % dépasse le temps restant. Le pilote doit battre la médiane constante du train et améliorer soit la MAE, soit le Brier intégré 3–15 du témoin sans γ. Ce filtre ne sélectionne aucun paramètre. Aucun réglage sur le pilote ou les plis externes. Les partitions 8173 et 9029 restent réservées. Données officielles uniquement, sans réseau, envoi ou écriture Git.
