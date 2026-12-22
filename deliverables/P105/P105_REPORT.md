# P105 — Arbres MAE, marché temporel, noyaux non linéaires

## Décision

**Conserver P104. Aucun nouveau candidat sélectionné.** Les 74 colonnes de prédiction distinctes ont toutes été calculées sur les 10 plis historiques, avec deux partitions des mêmes 5000 observations. 4680 configurations de mélange et segment ont été calculées. Aucun critère de sélection commun aux deux variantes (gain >= 0.001 chacune, poids <= 0.5, deux seeds positives, >=7/10 plis, IC bootstrap vendeur conditionnel positif) ne passe. Ne pas soumettre un CSV P105 : aucun CSV de test nouveau n'a été produit.

Le score public P104 transductive fourni par l'utilisateur est 2.67968 (5e). P96 avait 2.72441 (7e). Gain public constaté 0.04473. La première place de la capture est 2.32290, écart 0.35678 (13.31% du score P104). Ces valeurs publiques n'ont pas servi au fit ni aux sélections ci-dessous. Elles ne sont pas des OOF.

| Modèle | MAE OOF moyenne |
|---|---:|
| P104 inductif | 2.6351870455 |
| P104 transductif | 2.6280239488 |
| P105 décision inductive (inchangé) | 2.6351870455 |
| P105 décision transductive (inchangé) | 2.6280239488 |

## Expériences

1. **Temporal market graph** : 74 attributs de comparables construits sans discount, avec pools national et local (même ville / proximité), pondération technique, état, mois contemporain, mois voisins et précédents/suivants, pression en prix relatifs, densité et proportion de vendeurs et de km manquants. Exclusion de tous les comparables du même vendeur. Version inductive (référence extérieure uniquement), puis version transductive (8000 covariables train + test officiels, sans cible). L'ablation HGB médiane raw 21 feuilles s'améliore 3.630248 -> 3.520914, mais même ce modèle est nettement inférieur à P104. Les corrections LAD/CDF de P104 ne montrent aucun gain global.
2. **Direct LAD boosting** : 18 variantes par ancre I/T, arbres de profondeur 2/3, sous-échantillonnage lignes/colonnes, pseudo-gradient de signe lissé, mise à jour de chaque feuille par médiane pondérée du résidu sur l'échelle originale (avant clipping/plancher/shrinkage). 12, 30 et 60 étapes, corrections absolues/relatives, avec/sans marché temporel. Contrôle global maximal T +0.00014724, 5/10 plis.
3. **Kernel LAD** : Nyström à trois blocs (condition/marché, seller/presentation, prévision conditionnelle historique), deux largeurs RBF, noyau joint et interactions régime, 8 variantes par ancre. Le meilleur gain local T est 0.000232, global négatif. Les variantes sont différents modèles pénalisés, pas une recherche kNN.
4. **Graph transductif temporel** : 6 variantes sur T, deux designs (avec/sans le graphe transductif général en plus), correction relative/tail LAD et CDF. Les meilleurs résultats sont concentrés chez véhicules âgés à kilométrage connu, mais bootstrap conditionnel recouvre zéro.

## Meilleurs résultats exploratoires non retenus (base T)

| Action | Segment | Poids | MAE | Gain | Plis | IC 95% conditionnel |
|---|---|---:|---:|---:|---:|---|
| graphe temporel transductif + LAD relative | âge >=12, km connu (471) | .5 | 2.625480 | .002544 | 7/10 | [-.004059; .008733] |
| arbre LAD absolu 2, 12 étapes | particulier négociable km connu (1949) | .5 | 2.626897 | .001127 | 7/10 | [-.000055; .002386] |
| arbre LAD relatif 3, 12 étapes | professionnel négociable km connu (1211) | 1 | 2.626730 | .001294 | 7/10 | [-.001135; .003653] |
| arbre LAD absolu 2, 12 étapes | global | .2 | 2.627877 | .000147 | 5/10 | [-.000537; .000892] |

Les intervalles bootstrap rééchantillonnent 5000 fois les vendeurs, après moyenne du gain apparié des deux seeds pour chaque annonce. Ils ne tiennent pas compte de la recherche de variantes sur données OOF réutilisées. Même le meilleur résultat local est trop faible et incertain par rapport au gain recherché.

## Contrôles et limites

- Toutes les prédictions et les cibles externes ont été vérifiées par idx, id, pli et seed; les matrices numériques sont finies. Aucune cible extérieure n'entre dans le fit des modèles d'un pli. Les labels des folds sont réutilisés pour la recherche exploratoire; aucune confirmation indépendante. Les plis extérieurs historiques ne sont pas seller-disjoint (100–112 vendeurs communs par pli). GroupKFold dans la reconstruction des risques sur référence; les features historiques héritées ne sont pas strictement imbriquées.
- L'ancre P104 de référence utilisée est approximative : reconstruction cross-fitted des deux nouvelles routes ridge/tree sur proxy P103, sans reconstruction complète de la branche forêt des privés km absent. Ceci n'est pas une vraie réexécution P104 nested. P91 parité historique reste en échec, max 1.44870, moyenne .15416.
- Les deux exécutions initiales run.py et kernel.py ont levé une exception dans l'impression récapitulative *après sauvegarde des prédictions* (attribut pandas .T = transposition, au lieu de la colonne T). Corrigé dans les sources; les 10 CSV de chaque famille sont présents et leurs indices, labels, baselines et valeurs finies contrôlés par evaluate.py, sans réutiliser les logs erronés. time_trans.py terminé normalement. Pas de prétention que l'exécution initiale entière ait eu un code retour 0.
- Pas de n_messages, id seulement pour alignement, seller_id seulement regroupements/exclusions. Test covariates dans l'ablation explicitement transductive. Le règlement doit autoriser cette utilisation; aucune vérification du règlement privé ici. Pas de soumission.
- Environnement local sans lightgbm, catboost, xgboost, torch, tabpfn ni tabicl. Les expérimentations ne prétendent pas reproduire la stack historique ni tester ces architectures.
- Aucun saut important n'a été établi. Une nouvelle correction globale de P104 par le même paradigme ne justifie plus de soumission.

## Prochaine expérience P106 — changer la qualité du signal, pas les poids

**Priorité 1 : récupérer les lois originales plutôt que reconstruire un proxy.** Le fichier p106_capture_cdf.py est destiné à Codex dans le dépôt original (environnement Windows/historique). Il importe les modules dans l'ordre de P83, utilise p28 effectivement importé par P83_bis (run_executed.py), reconstruit seulement la distribution externe p0, pm, q, lo, hi, contrôle T3 sur les annonces négociables avec local_level archivé et impose max abs <=1e-8. Si échec, sauvegarde seulement le diagnostic environnement/source/erreurs, pas un artefact présenté comme exact. Ce script a été vérifié syntaxiquement mais ne peut pas être exécuté dans le runtime local sans LightGBM. Même une parité à un seul quantile est nécessaire mais pas suffisante pour affirmer l'égalité des CDF complètes; il faut si possible retrouver les CDF historiques originales, ou contrôler conjointement les PIT et autres composantes historiques. Aucun contournement P91.

**Priorité 2 : une partition groupée vierge pour les nouveaux modèles** (le fait que les 5000 labels aient déjà été vus historiquement empêche d'affirmer une indépendance absolue); fixer avant fit les 5 GroupKFold vendeurs, un budget et des candidats. Générer à l'intérieur de chaque pli les prédictions distributionnelles complètes du teacher historique sur les références à l'aide de sous-plis. Tester trois modèles seulement : calibration distributionnelle à atomes + quantile objectif, comparaison contre baseline de même taille et même split; et un learner tabulaire préentraîné indépendant si le règlement et les dépendances le permettent. Ne pas utiliser score public pour la sélection. Ne pas mélanger une validation nouvelle et score OOF historique comme si comparables.

**Critère go/no-go proposé :** pour un saut intéressant, viser au moins .03 MAE sur une partition groupée fixe, les gains sur chaque seed/pli et une complémentarité sur km manquant / voitures âgées. Une réduction > .10 est une hypothèse à tester, pas une promesse. Ne pas produire un candidat en l'absence d'un gain crédible.

## Reproduction

Archive incrémentale : sources p105_work, résultats par pli, caches non supervisés temporels, scripts et sélection dans deliverables/P105. Dépend des archives/code P92–P104 et données officielles déjà enregistrés. Exécuter run.py, kernel.py, time_trans.py puis evaluate.py. Les CSV oof_P105 conservent la baseline inchangée. Le P106 capture est séparé et non exécuté.
