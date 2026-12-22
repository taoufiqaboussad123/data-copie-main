# P111 — Audit P110 complet et calibration directement orientée MAE
Date : 20 décembre 2026 (Casablanca).
Statut : résultats exécutés et audités, aucune nouvelle soumission.
## Point de départ
P104 Transductive : 2.62802395 OOF historique répété (mêmes 5 000 lignes, deux seeds), 2.67968 public selon capture communiquée par l'utilisateur. Leader annoncé 2.32290. Ces scores ne sont pas comparables directement au contrôle seller-disjoint P106 (3.1396206571).
P110 : modèle réentraîné avec PIT correct pour les atomes 0 et 0.3; ce n'est pas la reproduction exacte de P83. P110_COMPLETE_RESULTS.zip importé, CRC valide; SHA256 04b50c641287ffddaa5e33ac0f530f2e1f53c459dd5eb4da583a613c1a2bd2b5.
## Audit
5 plis externes P106, 5 000 lignes distinctes, identifiants/cibles alignés sur train officiel, aucun vendeur partagé entre entraînement et validation externes. Les 15 archives internes couvrent chacune exactement leur partition externe d'entraînement, sans vendeur partagé dans les splits internes. CDF finies et monotones, PIT recalculés exactement et médianes/mélanges rejoués à 3.55e-15 près. Les MAE JSON sont reproduites. Ces vérifications établissent la cohérence des archives et des registres fournis; elles ne sont pas une répétition de l'entraînement LightGBM sur la machine de l'utilisateur.
## Résultats P110
| Modèle | MAE | Gain sur P106 |
|---|---:|---:|
| P106 contrôle | 3.1396206571 | 0 |
| P110 brut | 3.1910371602 | -0.0514165031 |
| P110 calibration globale | 3.1904777414 | -0.0508570843 |
| P110 calibration contextuelle | 3.0992997110 | 0.0403209461 |
| P110 mélange brut+contexte | 3.1333116391 | 0.0063090180 |
| P110 mélange CDF contexte+P106 (50/50) | 3.0501494436 | 0.0894712135 |
Gain du dernier mélange sur 5/5 plis; IC bootstrap apparié par vendeur [0.055770, 0.123491], 5000 rééchantillonnages conditionnels aux prédictions. Deux plis pilotes +0.109968; extension des trois autres plis +0.073301. Calibration contextuelle seule contre brut frais : +0.091737. Population négociable 3794 (+0.121654 MAE), prix ferme 1206 (-0.011775). Résultats segmentés descriptifs; ne pas optimiser une porte sur ces labels externes.
## P111 nouvel essai (protocole avant calculs dans p111_work/PROTOCOL.md)
Les vraies CDF internes de P110 permettent de recalibrer les logits avec une correction contextuelle monotone. Trois branches : BCE pondérée par longueur des intervalles et proximité de la médiane (focus), risque de décision lissé en unités de remise (risk), puis interactions de régime partagées (risk_interact). P106 reste gelé; mélange des CDF 50/50. Les labels des plis externes servent uniquement à l'évaluation. Replay calibration P110 maximal 1.79e-12; 15 optimisations de correction convergentes.
| Variante P111 | MAE mélange | Gain P110 mélange | IC bootstrap conditionnel | Plis gagnés |
|---|---:|---:|---:|---:|
| focus_pool | 3.0365603714 | 0.0135890722 | [0.003950, 0.023175] | 5/5 |
| risk_pool | 3.0347161756 | 0.0154332679 | [-0.001641, 0.032460] | 4/5 |
| risk_interact_pool | 3.0327845236 | 0.0173649201 | [0.000067, 0.034463] | 4/5 |
Aucune ne satisfait le seuil prédéfini de promotion (gain >=0.03, >=4/5, IC positif). Ne pas considérer P111 comme un nouveau champion de soumission. Le meilleur score exploratoire P111 baisse de 0.106836 face à P106; comparaison issue de variantes multiples sur plis déjà utilisés, pas une confirmation indépendante. P110 est la meilleure piste promue de ce protocole GroupKFold, pas un candidat Kaggle confirmé.
## Reprise : test de transfert P104 (obligatoire)
Depuis la racine data-copie-main du dépôt utilisateur, lancer dans son environnement LightGBM fonctionnel :
```powershell
python deliverables/P110/p110_fresh_cdf.py --root . --out p110_hist_84471613_1 --split historical --seed 84471613 --fold 1
python deliverables/P110/p110_fresh_cdf.py --root . --out p110_hist_84471614_1 --split historical --seed 84471614 --fold 1
```
Répertoires de sortie nouveaux; si existants, ne pas écraser et choisir un suffixe v2. ZIP complet des deux répertoires (oof.csv, inner_registry.json, inner_1/2/3.npz, fresh_cdf.npz, result.json). Le runner compare P104T et le blend POINT préfixé 30% de frais contextuel sur la règle historique (km connu ancien ou km manquant prix négociable). Aucun historique CDF exact n'est rétabli. Ne pas utiliser le leaderboard pour choisir les poids.
En cas de succès sur les deux pilotes, étendre aux dix plis historiques et évaluer par seed, détail de recouvrement vendeurs, bootstrap par vendeur en traitant les répétitions comme corrélées; prévoir une confirmation non réutilisée si disponible. Ensuite seulement produire une prédiction test via entraînement complet des experts et recette gelée, sous réserve des règles de compétition sur transduction. Sinon, conserver P104 et travailler la complémentarité de modèle direct sur mécanismes de négociation avec estimation imbriquée. P111 n'est pas promu et ne doit pas être substitué à P110 sans nouvelle vérification.
## Inventaire et reproduction
- deliverables/P111/*.csv : scores P110/P111, folds, intégrité, segments, scores probabilistes approchés (CRPS règle gauche), OOF.
- p111_work/: scripts d'audit, calibration et synthèse, protocole, CDF P111 par pli, journaux et paramètres d'optimisation.
- p111_work/p110_import/: cinq dossiers P110 complets importés de l'archive utilisateur.
- deliverables/P110/p110_fresh_cdf.py : runner déjà utilisé (copie inchangée).
Les scripts P111 sont archivés tels qu'exécutés dans le workspace. Dépendances : Python, NumPy, pandas, SciPy, sklearn; ils utilisent artifacts/data/train.csv dans ce workspace (le dépôt local a data/train.csv), deliverables/P106/group_folds.json, deliverables/P106/P106_grouped_oof.csv, p106_work/group_cdf_{1..5}.npz. Ces dépendances historiques ne sont pas dupliquées dans le ZIP P111; garder les packs précédents et les données officielles. Pour reproduire les scripts P111, disposer le fichier train officiel au chemin artifacts/data/train.csv ou adapter les deux chemins explicites. Les commandes pour le runner P110 ci-dessus utilisent le layout Windows habituel et ne nécessitent pas cet ajustement.
