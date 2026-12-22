# P44 · Confirmation de la correction géographique

La correction à 0,02° confirme un gain sur les deux découpages réservés. La MAE passe de 3,14102 à 3,04436 sur 8173, puis de 3,11942 à 3,01654 sur 9029. Les dix plis sont favorables. S9 et ses fichiers historiques restent inchangés.

| Graine | Gain | IC bootstrap vendeur à 95 % |
|---|---:|---|
| 8173 | 0,09666 | [0,07624 ; 0,11881] |
| 9029 | 0,10289 | [0,08235 ; 0,12484] |

Les intervalles conditionnent sur les prédictions obtenues et utilisent 5 000 tirages de vendeurs. Les deux découpages portent sur les mêmes annonces. Les résultats mesurent la stabilité sur ces découpages et ne constituent pas deux échantillons indépendants. Le score Kaggle de cette correction reste inconnu.

## Séparation des données

Pour chaque pli, les trois branches S8 et P22 sont réentraînées sur son train. La cible de validation est masquée avant toute prédiction. Les voisins sont sélectionnés exclusivement dans ce train, parmi les annonces négociables de la même ville et d’un autre vendeur. La moyenne de référence de la ville utilise son train. Les cibles de validation servent au calcul des erreurs après prédiction. Le script d’analyse reproduit la correction à partir des seuls voisins du train et vérifie les identifiants, les indices et les prédictions enregistrées.

La règle figée est `clip(S9 + 0.5 × n/(n+5) × (m − M), 0, 100)` avec `m` la moyenne des voisins à distance strictement inférieure à 0,02° et `M` la moyenne des négociables de la ville. Sans voisin ou pour un prix ferme, S9 est conservé. Les paramètres viennent de P43.

Le processus a été limité à 11 des 22 processeurs logiques accessibles par affinité Windows. Les bibliothèques de calcul ont été limitées à un thread par réglage des pools. Cette limite porte sur les ressources CPU du processus.

## Améliorations possibles après autorisation

- Distance. Comparer une distance tenant compte de la latitude à la distance en degrés. Fixer la conversion avant évaluation.
- Pondération. Donner davantage de poids aux voisins proches, avec une régularisation vers la moyenne de la ville lorsque le voisinage est peu fourni.
- Voisinage adaptatif. Utiliser un nombre fixe de voisins avec un rayon maximal pour limiter les comparaisons éloignées dans les zones peu denses.

Les partitions 8173 et 9029 ont maintenant été consultées pour cette confirmation. Toute sélection future sur ces résultats serait exploratoire et demanderait une autre évaluation indépendante. Aucune variante supplémentaire, soumission Kaggle ou opération Git n’a été lancée.

[Résultats détaillés](results.json) · [Protocole](PROTOCOL.md) · [Script](run.py) · [Analyse](analyze.py) · [OOF 8173](oof_8173.npz) · [OOF 9029](oof_9029.npz).
