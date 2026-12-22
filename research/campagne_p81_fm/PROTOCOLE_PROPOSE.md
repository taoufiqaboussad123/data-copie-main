# P81 — Protocole proposé, non exécuté

## Modèles

Pour un vecteur creux x, une machine de factorisation prédit
f(x) = b + Σ wᵢxᵢ + Σᵢ<ⱼ ⟨vᵢ,vⱼ⟩ xᵢxⱼ.
Les vecteurs v de dimension k partagent l’information entre interactions.
Le rang 0 supprime le dernier terme. Tester k=2 puis k=4 si le pilote de
rang 2 justifie le coût. Un témoin supplémentaire de rang 0 avec quelques
croisements explicites régularisés distingue l’effet des interactions de
celui de leur factorisation.

Entrées disponibles au moment de prédire, marque, modèle, version,
ville, type de vendeur, année par tranches de quatre ans, kilométrage et
son indicateur d’absence, prix affiché normalisé, équipements binaires.
Exclure cible, id et n_messages. Le seller_id n’est pas retenu dans le
modèle principal, vu sa forte cardinalité. Une éventuelle ablation séparée
avec regroupement des vendeurs rares exige une justification préalable.
Regrouper les modalités rares dans chaque apprentissage, conserver une
modalité distincte pour l’absence et une règle de repli pour l’inconnu.
Les seuils et statistiques d’échelle ne voient jamais la validation.

Perte absolue moyenne sur Y/10 et pénalité L2 sur w et V, intercept libre.
Préfixer une petite grille de pénalité, par exemple 0,001 et 0,01,
sélectionnée uniquement dans trois sous-plis internes. Initialisation des
facteurs et ordre des lots fixés par graine. Optimisation par sous-gradient
ou Adam sur la perte absolue, avec arrêt choisi dans les sous-plis et
contrôle de convergence. Aucun réentraînement selon les scores externes.

## Comparaison

Réutiliser les cinq plis de développement 220319 et les prédictions S11/T4
de P83-ter après vérification des identifiants. Ne pas consulter les
partitions de confirmation. Comparer rang 0, rang 0 avec croisements,
rang 2, puis éventuellement rang 4. Rapporter MAE, gains appariés par pli,
bootstrap vendeur à 5 000 tirages avec correction des comparaisons,
segments et complémentarité des résidus. Un seul mélange prédéfini
50 % S12 + 50 % FM est évalué pour les candidats retenus. La sélection
des paramètres et des époques reste interne à chaque pli externe.

Pilote de coût et de convergence sur un sous-pli interne avant les cinq
plis. Fixer un plafond de temps lors de l’autorisation. Si la convergence
ou le coût est insuffisant, arrêter. Les résultats sur les plis historiques
seront exploratoires. Une confirmation sur des découpages neufs demande
une autorisation séparée. Vérifier tout particulièrement le segment des
anciens négociables sans kilométrage, sans ajustement après observation.
