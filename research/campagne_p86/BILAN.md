# P86 — Régimes latents de négociation

## Décision

P85 est clos. P86 reste descriptif. Une association entre âge et fréquence des remises ≥ 15 est reproductible sur les cinq plis dans le segment prioritaire. Elle justifie une étude de faisabilité, pas l'affirmation de deux régimes latents prédictibles. Aucun modèle de mélange n'a été entraîné.

## Données et méthode

Train officiel uniquement, empreinte contrôlée. OOF S11 et T4/S12 de P83-ter alignées par identifiant et pli 220319. Les 492 annonces ciblées sont négociables, d'année ≤ 2011 et sans kilométrage. Les remises observées servent aux diagnostics uniquement. Les partitions réservées ne sont pas utilisées.

La distribution sépare les atomes 0 et 0,3 de la queue Y > 0,3. Les histogrammes de queue changent de largeur et d'origine. Les pics sont descriptifs, sans test d'existence de modes. Les profils par tranches de prédiction S12 permettent une comparaison grossière à niveau prédit comparable. Les associations de rang avec les indicatrices Y ≥ 10 et Y ≥ 15 sont centrées dans les cellules pli × tranche S12, parmi les observations Y > 0,3. Les cellules de moins de huit observations ou sans variation sont écartées. Les IC bootstrap vendeur, 4 000 tirages, sont corrigés par Bonferroni pour dix contrastes. Les résultats restent exploratoires, après de nombreuses campagnes sur ces plis.

## Résultats

Sur les 492 annonces, 93 sont à zéro, 24 à 0,3 et 375 au-dessus. La médiane de la queue est 13,9 %, avec quartiles 8,9 et 20,8 %. Parmi les 375, 254 atteignent 10 % et 170 atteignent 15 %. La MAE du segment vaut 6,35596 pour S11 et 6,32844 pour S12.

Les histogrammes agrégés à largeur 2 présentent des sommets autour de 9 et 19, qui varient selon les découpages et plis. Dans la tranche de prédiction S12 entre 8 et 15, 200 remises sont au-dessus de 0,3, avec pics autour de 10 et 20 pour certaines largeurs. Les tailles par pli sont 40, 43, 38, 43 et 36. Ces sommets ne permettent pas d'identifier deux populations. Les autres tranches sont parfois très petites.

Dans les cellules retenues, la corrélation de rang centrée âge / indicatrice ≥ 15 est 0,206, IC corrigé [0,056 ; 0,353], n = 353. Les cinq corrélations par pli sont 0,146, 0,230, 0,036, 0,146 et 0,426. L'âge / ≥ 10 donne 0,068 [−0,076 ; 0,216]. Pour ≥ 15, vendeur professionnel donne 0,133 [−0,018 ; 0,292], écart économique A −0,110 [−0,252 ; 0,030], log-prix −0,050 [−0,194 ; 0,095]. Casablanca −0,071 [−0,206 ; 0,069]. Seul le contraste âge / ≥ 15 satisfait les critères descriptifs d'intervalle et de signe sur quatre plis. Ces associations ne mesurent pas le gain sur la médiane ni le gain au-delà de S12.

## Nouveauté historique

- P13 ajuste conjointement valeur et négociation, avec une question d'identifiabilité. Pas de mélange de Laplace à gating.
- P14 compare une ou deux lois logistiques tronquées avec poids constants ou conditionnels et masses séparées. C'est le précédent le plus proche. Sur deux plis, deux composantes conditionnelles 3,67830 contre P12 3,18491. Changer la famille en Laplace ne constitue pas à lui seul une justification de gain.
- P22 reconstruit une médiane depuis les masses et neuf quantiles de queue, sans deux experts paramétriques identifiés.
- P29 compare loi transformée, masse séparée et queue tronquée. Le gain du mélange à masse séparée est exploratoire, +0,00529 contre S9. Aucun gating à deux experts de Laplace.
- P69 partage un champ spatial entre mécanismes zéro, 0,3 et queue normale sur log(Y−0,3). A2 perd 0,49394 sur le premier pli face à S11. Le partage spatial n'est pas un mélange de deux experts conditionnels.

## Proposition conditionnelle

L'association d'âge motive au plus un pilote futur, sous autorisation. Estimer séparément p0 et p03, puis, pour la queue, deux lois de Laplace de paramètres localisation et échelle positive, chacune normalisée sur le support retenu. Si la cible est arrondie au dixième, vérifier la convention et calculer les probabilités des intervalles d'arrondi. Pour une borne basse a et haute b, chaque CDF tronquée vaut (F_k(y)−F_k(a))/(F_k(b)−F_k(a)). Une porte sigmoid régularisée sur âge et variables économiques donne w ; la CDF de queue est w F1_tr + (1−w) F2_tr. Les composantes ne sont pas des groupes observés. Prévoir ordre des localisations, plancher d'échelle et pénalisation forte pour limiter les solutions dégénérées.

La médiane complète vaut 0 si p0 ≥ 0,5, puis 0,3 si p0+p03 ≥ 0,5. Sinon inverser la CDF de queue au niveau (0,5−p0−p03)/(1−p0−p03), puis prendre le premier niveau admissible atteignant 0,5 si la loi est discrétisée. Comparer à un seul expert et à P22/S12, en validation strictement imbriquée. Séparer sélection et évaluation, contrôler calibration et MAE par pli, notamment le segment ancien sans km. Un gain de vraisemblance seul ne suffit pas. Ne pas déployer sans gain confirmé.

## Limites

Conditionner sur Y > 0,3 sert uniquement à décrire la queue après observation. À l'inférence cette appartenance est inconnue et doit être intégrée probabilistiquement. Des arrondis, une distribution asymétrique ou des covariables omises peuvent produire les pics. Les cinq entraînements OOF se chevauchent et les contrastes ne corrigent pas toute la recherche historique. Aucune preuve de gain prédictif ni de mécanisme économique causal.

[Résultats](results.json) · [Profils conditionnels](conditionnel.json) · [Diagnostic](diagnostic.py) · [Profils](conditionnel.py)

Aucun entraînement, aucune donnée externe, aucune soumission ni opération Git. S11, S12 et les partitions réservées sont préservés.
