# P63-A · bilan du pilote CPU

## Décision

**Ne pas lancer la validation complète de cette configuration.** Sur le pli 1 de développement, le FT-Transformer obtient une MAE de **4,08366** contre **3,20976** pour S11. Le gain S11 moins Transformer vaut **−0,87391** point, avec un intervalle bootstrap par vendeur à 95 % de **[−1,08149 ; −0,66535]**. Le résultat porte sur un seul pli exploratoire. S11 reste la référence Kaggle à 2,90427.

## Comparaison appariée

| Segment | Annonces | MAE S11 | MAE Transformer | Gain |
|---|---:|---:|---:|---:|
| Toutes | 1 000 | 3,20976 | 4,08366 | −0,87391 |
| Prix ferme | 247 | 2,33722 | 2,38745 | −0,05023 |
| Négociables | 753 | 3,49597 | 4,64006 | −1,14409 |
| Anciens négociables sans km | 96 | 7,02434 | 8,78737 | −1,76304 |
| Professionnels | 401 | 2,72296 | 3,53790 | −0,81494 |
| Particuliers | 599 | 3,53564 | 4,44902 | −0,91338 |

Les prédictions S11 et les 1 000 identifiants du pli ont été contrôlés. Les résultats ont été recalculés depuis les prédictions archivées. S11 utilise un voisinage géographique supervisé, alors que le réseau reçoit les coordonnées comme variables. La comparaison porte sur les deux recettes complètes.

## Apprentissage et ressources

La sélection interne a retenu l’époque 32 sur 42. La MAE interne vaut 3,95448 à l’époque 32 puis 4,10891 à l’époque 42. La perte moyenne des lots d’entraînement passe de 3,69570 à 3,59201 sur ces deux époques. Ce décalage suggère du surapprentissage après l’époque 32. Les pertes d’entraînement sont mesurées avec dropout et sans bornage, ce qui limite la comparaison directe.

Le pilote a duré 507,8 s sur 600 s autorisées. Il a utilisé 1 954,3 s CPU cumulées, soit environ 3,85 cœurs en moyenne. L’affinité était limitée à 11 processeurs logiques sur 22 et PyTorch à quatre threads. Le pic de mémoire du processus était de 393,8 Mio. Aucun GPU n’a été utilisé.

## Archives

[Résultats](pilot_fold1/results.json) · [Audit](pilot_fold1/audit.json) · [Courbe interne](pilot_fold1/inner_history.json) · [Prédictions](pilot_fold1/predictions.npz) · [Paramètres](config.json) · [Environnement](ENVIRONNEMENT.md). Le code, les poids et le prétraitement sont archivés dans ce dossier. Le manifeste donne leurs empreintes.

Les partitions 8173 et 9029 n’ont pas été utilisées. Aucun modèle préentraîné ni donnée externe. Aucune soumission Kaggle, opération Git, validation complète ou expérience P63-B.
