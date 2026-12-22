# Checkpoint P107 → P108 — 19 décembre 2026

## Reprise immédiate
L'utilisateur souhaite préserver l'avancement avant reconstitution de son quota. Reprendre ici sans relancer en boucle les campagnes P88–P107. Le dossier complet P97–P106 est déjà livré dans P97_P106_ALL_RESULTS.zip ; les archives antérieures sont distinctes. Les trois livrables P107 transmis par l'utilisateur sont inclus dans ce checkpoint sans modification (report, résultats, parité). Le runner hurdle et l'OOF partiel décrits dans le rapport P107 sont sur le dépôt local de l'utilisateur et n'ont pas été transmis à cette session. Aucun nouveau modèle entraîné dans cette session, aucune soumission.

## Référence retenue
- P104 Transductive : MAE historique OOF répétée 2.628023948764352 ; score public 2.67968 (5e, dernière capture de l'utilisateur). Leader 2.32290 ; écart public 0.35678, soit 13.31% du score actuel. Ne pas régler les modèles sur le public, qui ne couvre qu'environ la moitié du test.
- P104 Inductive : OOF 2.63518705. Vérifier l'autorisation de l'utilisation transductive des covariables de test selon le règlement. Les deux seeds historiques portent sur les mêmes 5000 lignes, avec vendeurs partagés entre les partitions ; pas de confirmation indépendante.
- Candidat conservé : deliverables/P104/P104_TRANSDUCTIVE_EXPLORATORY_not_submitted.csv (nom historique ; utilisateur l'a soumis).
- P105 et P106 : aucun gain robuste. P106 pool vendeur-disjoint 3.1396206571 sur 5 plis ; non comparable directement à P104.

## P107 — résultats fournis
- 1391/1391 fichiers du manifeste P97–P106 contrôlés conformes selon le rapport.
- Parité T3 échouée sur seed 84471613 pli 1 : 718 négociables, 535 divergentes, max 1.4486975273, moyenne négociables .2147099436 (moyenne sur 1000 .1541617395). Identique à P91. Seuil 1e-8 maintenu. Pas de CDF sauvée. Sources historiques intactes selon audit rapporté, mais environnement P83 exact inconnu. Ne pas relancer les neuf plis si le premier ne passe pas ; ne pas prétendre qu'une parité quantile valide à elle seule la CDF entière.
- CatBoost médiane : 3.5646420303 vs pool P106 3.2143782877 sur les mêmes 1342 observations pli 1 ; gain -0.3502637426, IC conditionnel vendeur [-.4661677887, -.2453070568]. Pli 3 non exécuté après rejet du processus signalant une connexion externe de télémétrie Visual Studio. Pas de score cinq plis CatBoost. Le critère prédéfini de deux plis positifs est impossible pour cette médiane directe : abandonner cette variante.
- Hurdle CatBoost et pool CDF 50/50 avec P106 : scripts/protocole préparés dans p107_work du dépôt utilisateur, non exécutés. Récupérer p107_work/catboost_hurdle.py et p107_work/PILOT_PROTOCOL.md si nécessaire.
- TabPFN : interdit par le HANDOVER selon le rapport P107 en l'absence de preuve de changement. Ne pas lancer ni télécharger de poids. Ne pas contourner le blocage de connexion/télémétrie ; reprendre exclusivement dans un environnement autorisé vérifié.

## Analyse P108 effectuée maintenant — budget d'erreur disjoint
Sur les données officielles 5000 train et 3000 test, deux OOF P104T alignés exactement par idx/id/cible. MAE par ligne = moyenne des deux erreurs absolues (pas erreur de la moyenne des prédictions). Répartitions par km absent / âge >=12 (2019-reg_year) km observé / autres km connus, prix ferme ou négociable, dealer ou particulier. Les 12 segments sont disjoints. P108_ERROR_BUDGET.csv contient les nombres train/test, MAE, contribution globale et scénario hypothétique de réduction de 20%. Aucun nouveau fit.

- Km absent : 816 lignes, contribution .820737 au MAE, 31.23% de l'erreur.
- Ancien km connu (471) + km absent (816) : 1287 lignes (25.74%), contribution 1.187704, 45.19% de l'erreur. Hypothèse 20% de réduction sur ces segments sans dégrader les autres : gain global .237541, NON mesuré.
- Négociables à km manquant : particulier 410, MAE 5.103349 ; dealer 224, MAE 6.122319 ; ensemble contribution .692755. Réduction de 20% = .138551, hypothétique.
- Négociables hors anciens, km connu : 2804 lignes, contribution 1.186454 (45.15% de l'erreur). Ne pas négliger le volume important des observations ordinaires.
- Négociables anciens ou km absent : contribution .994329. La difficulté n'implique pas un signal exploitable. Le gain public .35678 n'est pas équivalent à un gain OOF et ces scénarios arithmétiques ne sont pas des prévisions.
- Méthode précédente P104 masked transport, imputation/pondération, graphes net-price, interactions, experts résiduels et spatial TV déjà testés sans gain majeur ; P106 AE/inventaire et diagnostic MoE non imbriqué sans gain substantiel. Ne pas répéter ces variantes sans nouvelle hypothèse.

## P108 — priorité à la reprise (non exécutée)
1. Demander le bundle complet P107 (p107_work, deliverables/P107, p107_results_group/fold_1.csv, logs et protocole). Vérifier intégrité et version du runner hurdle sans substituer de dépendance ni utiliser un service externe.
2. Pilote hurdle CatBoost proposé dans P107 : masses P(Y=0), P(Y<=0.3), quantiles conditionnels de queue, CDF monotone ; pool égalitaire CDF avec P106. Vérifier l'orientation cumulative, normalisation, extraction de médiane, alignment par idx/id/y, absence de labels externes. Exécuter uniquement en environnement autorisé, plis vendeur-disjoints 1 et 3. Référence P106 mêmes lignes. Porte de décision : gain pondéré >=.03 et deux plis gagnés (règle P107). Sinon arrêter cette famille. Ce pilote mesure une distinction de distribution, pas la nouvelle validation de P104.
3. En parallèle scientifique (pas conditionné au résultat du hurdle), auditer la provenance des variables manquantes, les profils de prix et de négociation et l'hétérogénéité des erreurs sur les 12 segments. Chercher une nouvelle source de signal dans les seules covariables admissibles (pas n_messages, pas IDs comme variables de prédiction). Par exemple, réexaminer un modèle génératif structurel de la loi de remise selon disponibilité du km, en distinguant régimes de négociation, masses et dispersion, avec paramètres partagés plutôt que 12 petits modèles indépendants. Tester par ablation contre un modèle identique sans ce facteur et avec les anciennes features. Cette hypothèse n'est pas démontrée et il faut vérifier les travaux censurés/hurdle P22/P104/P106 pour ne pas dupliquer.
4. Si nouveau signal, construire expert spécialisé ou mixture à poids appris par validation imbriquée réelle (inner OOF uniquement dans train externe ; pas d'OOF historiques aplaties comme features supervisées). Conserver CDF complètes à chaque pli. Exiger gain global et stabilité avant extension ; cibler .10 de réduction comme objectif de recherche, pas comme promesse. Les cinq plis groupe et les deux seeds historiques sont distincts ; comparer uniquement sur mêmes plis. Toute sélection est exploratoire en l'absence d'un jeu indépendant non utilisé.
5. Reconstitution P83 en branche séparée seulement si les CDF originales ou environnement historique exact deviennent disponibles. Ne pas bloquer toute la recherche sur la parité.
6. Mettre à jour le checkpoint, résultats, protocole, scripts et prédictions avant chaque pause ; aucune nouvelle soumission sans candidat crédible et décision utilisateur.

Reprendre avec : « Continue à partir du checkpoint P108. Exploite les fichiers P107 et le budget d'erreur. Ne relance pas les expériences déjà rejetées. »
