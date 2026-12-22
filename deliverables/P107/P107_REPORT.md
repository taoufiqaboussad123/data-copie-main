# P107 — Benchmark vendeur et contrôle de reconstruction P83

## Décision

**P104 Transductive reste le meilleur candidat** (MAE répétée historique 2,62802395 ; score public 2,67968 et rang 5 communiqués par l'utilisateur). Aucune amélioration structurelle validée par P107. La reconstruction historique échoue à nouveau à la parité; seul le premier pli du pilote CatBoost médiane a été calculé avant blocage d'exécution. Le résultat est nettement inférieur au contrôle P106 sur les mêmes observations.

## 1. Intégrité et dépendances

- README P97–P106 et rapports P104/P105/P106 lus. `MANIFEST_SHA256_P97_P106.csv` : **1391/1391 fichiers**, tailles et SHA-256 conformes; aucun absent ni modifié. Le tableau complet est `p107_work/manifest_audit.csv` et son résumé `p107_work/audit.json`.
- Les trois CSV officiels ont les empreintes historiques; dix NPZ P83-quater-reprise présents et conformes aux SHA-256 de `verifications.json`; dix caches `p103_work/graph_features_<seed>_<fold>.npz` présents et conformes au manifeste P97–P106. Les quatre NPZ originaux du dossier P83-quater sont absents mais leurs copies dans P83-quater-reprise ont les bonnes empreintes. Les scripts historiques contrôlés (P22, P28 exécuté, P83-bis/ter/quater) sont intacts.
- Python par défaut ne dispose pas de LightGBM/CatBoost. Environnement local disponible : Python 3.12.16 Windows, NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1, scikit-learn 1.9.1, LightGBM 4.7.0, CatBoost 1.2.10. Le manifeste P28 cite Python 3.13.15 et pandas 3.1.1 (les autres versions numériques listées y correspondent). Les environnements P104/P106 archivés sont Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, sklearn 1.8.0. L'environnement P83 exact n'est pas établi; ne pas confondre ces environnements historiques différents.

## 2. Capture CDF : échec contrôlé

Le script d'origine `deliverables/P105/p106_capture_cdf.py` a été exécuté avec `--root . --out p106_cdf --seed 84471613 --fold 1` dans l'environnement local équipé de LightGBM. Il importe les sources dans l'ordre P83 et résout effectivement `research/campagne_p28/run_executed.py`, avec LightGBM à quatre threads. Comparaison de la reconstruction du quantile au `local_level` historique sur les annonces négociables :

| Mesure | Valeur |
|---|---:|
| Tolérance | 1e-8 |
| Annonces négociables | 718 |
| Max absolu T3 | 1,4486975273353533 |
| Moyenne absolue sur négociables | 0,21470994364198034 |
| Divergences | 535/718 |

Il s'agit exactement de la divergence P91 (sa moyenne 0,1541617395 était calculée sur les 1000 observations, dont les fermes inchangées). Les sources et l'ordre sont contrôlés; P91 avait également vérifié une reconstruction répétable dans cet environnement. Les différences de versions/plateforme peuvent expliquer l'écart, mais la cause n'est pas démontrée. Les archives P83 ne contiennent pas les CDF complètes originales. Le script a levé `RuntimeError` et sauvegardé **uniquement** `p106_cdf/parity_84471613_1.json`. Aucun seuil assoupli, aucune CDF présentée comme exacte et aucun des neuf autres plis lancé. Même une future parité au seul quantile T3 ne garantirait pas l'identité de toute la CDF.

## 3. Pilote P107

Protocole fixé : GroupKFold vendeur P106, plis pilotes 1 et 3; zéro vendeur partagé dans chacun des cinq plis (tailles 1342, 926, 863, 1104, 765). Critère d'extension : >=0,03 de gain pondéré contre le pool P106 et deux plis pilotes positifs. CatBoost quantile 0,5 avec les paramètres du script fourni (1200 arbres, depth 6, taux .045, L2 8, seed 107, catégories natives, CPU avec 8 threads au maximum). Le benchmark fourni a été lancé sans modification, sans option préentraînée. P32/P38 avaient déjà constaté des échecs CatBoost MAE sur d'autres protocoles; ici seule la comparaison à la nouvelle partition et aux contrôles P106 est nouvelle.

**Interruption :** le contrôle automatique d'exécution a rejeté la suite du processus en signalant une connexion externe de télémétrie Visual Studio, non autorisée ni démontrée limitée à des métadonnées sans sensibilité. Le premier fichier `p107_results_group/fold_1.csv` avait été produit. Le pli 3 et le résumé du runner ne sont pas présents. Il ne faut pas interpréter cette interruption comme un échec technique de CatBoost ni supposer le contenu de la télémétrie. Aucun contournement et aucune nouvelle exécution de cet environnement n'ont été tentés. Les analyses ci-dessous utilisent seulement le fichier déjà sauvegardé et les archives locales.

| Modèle | MAE pli 1 (1342) | Gain vs pool P106 | MAE 5 plis P106 (archive) |
|---|---:|---:|---:|
| Pool P106 hurdle + censuré | 3,214378 | 0 | 3,139621 |
| Hurdle contrôle P106 | 3,303461 | -0,089083 | 3,270658 |
| Censuré contrôle P106 | 3,328065 | -0,113686 | 3,205523 |
| Pool + AE inductif P106 | 3,197797 | +0,016581 | 3,140789 |
| Pool + AE transductif P106 | 3,222802 | -0,008424 | 3,145088 |
| CatBoost médiane P107 | 3,564642 | **-0,350264** | Non mesuré |

Le bootstrap apparié conditionnel par vendeur (5000 tirages, seed 107000) donne IC 95% [-0,466168 ; -0,245307] au gain CatBoost. L'échec net du premier pli suffit à rendre impossible le critère de deux plis positifs pour la médiane directe. Il ne permet pas de chiffrer le score moyen des deux plis ou des cinq plis. Pas de validation historique P104 du candidat direct.

**Hurdle CatBoost** : configuration écrite dans `p107_work/PILOT_PROTOCOL.md` et runner distinct `p107_work/catboost_hurdle.py`, **non exécuté** suite au blocage (syntaxe contrôlée, pas de validation de l'entraînement). Deux classifieurs natifs pour les masses, puis une seule tête MultiQuantile sur la queue stricte et projection CDF monotone. Pool prédéfini 50/50 des CDF CatBoost et P106 sur les mêmes plis (médiane de la CDF résultante, pas moyenne des médianes). Aucun score inventé. Les cinq CDF groupées P106 déjà archivées ont été vérifiées sans apprentissage : erreur max du pool vs moyenne des deux CDF 4,47e-8 (stockage float32), reconstruction des médianes à moins de 7e-6. Elles sont utilisables pour une future comparaison groupée; elles ne reconstruisent pas P83. Détails `p107_work/group_cdf_integrity.csv`.

**TabPFN** : non lancé. Le HANDOVER de la compétition interdit l'apport externe et les modèles préentraînés, sans preuve locale de changement. Le paquet n'est pas disponible dans l'environnement CatBoost. Aucun poids téléchargé. Ne pas utiliser de modèle préentraîné tant que règlement/licence/environnement ne sont pas vérifiés.

## 4. Résidus et populations

CatBoost médiane sur pli 1 : corrélation des résidus signés avec le pool P106 = 0,91692; médiane du résidu y-p = -0,12542 (pool : 0), erreur plus faible pour 30,63% des annonces et plus forte pour 56,41%. Oracle observationnel à 2,67618 si l'on sélectionnait a posteriori entre les deux prédictions pour chaque annonce avec la cible; **irréalisable**, et la forte corrélation ne démontre aucune complémentarité exploitable.

| Segment (pli 1) | N | MAE CatBoost | Gain contre pool P106 |
|---|---:|---:|---:|
| Ferme | 363 | 2,04764 | -0,35637 |
| Négociable | 979 | 4,12712 | -0,34800 |
| Professionnel | 754 | 2,99721 | -0,32723 |
| Particulier | 588 | 4,29227 | -0,37980 |
| Km absent | 240 | 6,20697 | -0,40830 |
| Age >=12 selon définition 2019-année | 213 | 6,39895 | -0,54137 |
| Prix 1er quartile | 351 | 5,42077 | -0,58455 |
| Pro négociable km absent | 92 | 6,83694 | -0,00393 |

Tous les segments préspecifiés perdent sur ce pli, même le plus proche du contrôle (professionnels négociables km absent). Les quartiles sont purement descriptifs sur covariables prix normalisées (<1000 x1000), pas utilisés comme sélection de modèle.

P104 historique, **protocole distinct** : MAE répétée retrouvée de 2,6280239488 sur les mêmes 5000 annonces dans les deux seeds. Les 816 annonces km absent (16,32%) contribuent 31,23% de l'erreur absolue totale; les 797 véhicules anciens (15,94%) 27,85%; le quartile de prix bas 36,6%. Ces populations se recouvrent. Segment particulier négociable km absent : MAE 5,10335 ; professionnel négociable km absent 6,12232. Les biais médians sont souvent proches de zéro, donc difficulté != biais médian exploitable. Aucune comparaison CatBoost-P104 appariée valide n'est disponible, et aucune correction n'a été entraînée sur les OOF P104 aplaties. Les erreurs par vendeur sont fournies séparément pour chaque protocole, pas comme un gain contre P104.

## 5. Limites, contrôles et poursuite

- Les 1342 prédictions CatBoost ont été contrôlées par idx, ID, y, pli et finitude; le registre GroupKFold a été contrôlé par couverture exacte et absence de vendeur commun. Le runner ne lit que train.csv, exclut `n_messages`, ne prédît pas avec id/seller_id; seller_id utilisé pour séparation/exclusion des comparables. Les labels du pli externe ne sont pas transmis à predict; le prétraitement et les catégories s'ajustent sur le train autorisé. La présence historique de vendeurs communs (100–112) dans P83 est confirmée; ce n'est pas la partition groupée. Les gains et IC ici sont descriptifs, tous les labels ayant été vus historiquement. Aucun réglage au leaderboard, aucune soumission, aucun candidat test nouveau.
- La meilleure piste P107 est encore **non testée** : tête hurdle CatBoost et mélange CDF fixé avec P106. Reprendre uniquement dans un environnement local vérifié sans télémétrie externe; lancer le runner hurdle sur plis 1/3, vérifier les scores et les CDF, appliquer le seuil prévu. Si la parité P83 peut être rétablie, reprendre l'étape CDF séparément. Ne pas prolonger à cinq plis ou aux partitions historiques sans succès du pilote et ne pas présenter un pool P106 groupé comme P104 historique.
- Le gain de 0,10 ou plus n'est pas démontré. Le candidat public déclaré reste P104T; aucune soumission automatique.

## Artefacts

Rapports et tableaux dans `deliverables/P107` : résultats, plis, segments, vendeurs, environnement, diagnostics, OOF partiel (1342, pli 1). Dans `p107_work` : audit SHA-256, protocole, script d'analyse et runner hurdle non exécuté. Dans `p106_cdf` : diagnostic de parité sans CDF récupérée. Dans `p107_results_group` : configuration et prédictions brutes du seul pli achevé. Les résultats P0–P106 n'ont été ni supprimés ni écrasés.
