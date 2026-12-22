# P30 · H3, inférence inverse du prix

## Préenregistrement avant entraînement

Le diagnostic [interne](diagnostic.json) utilise seulement les négociables du premier train externe. Les classes ont toutes du support. La corrélation rang de la classe–log-prix vaut −0,110 globalement et la corrélation centrée dans les strates marque/modèle/cohorte/absence km de taille ≥ 5 vaut +0,201 sur 1 420 lignes. Cette inversion descriptive souligne la composition des populations. Elle ne prouve pas un mécanisme causal.

- Cinq plis KFold 220319, identiques à S9. Entraîner sur les négociables de chaque train. Conserver exactement S9 sur les prix fermes. Aucun identifiant d’annonce, message ou variable dérivée du prix dans X. Les prix sont normalisés comme dans les références puis logarithmés.
- Classes fixées {0}, {0,3}, ]0,3 ; 3], ]3 ; 6], ]6 ; 10], ]10 ; 15], ]15 ; 22], >22. Les remises doivent être nulles ou ≥ 0,3. Le support et la répartition empirique dans chaque classe proviennent uniquement du train correspondant.
- Prior : logit séparé pour zéro, puis logit ordinal à rapports proportionnels pour les sept classes positives. Seuils croissants par incréments softplus, pénalité 0,001 sur les coefficients, 500 itérations maximum. X contient caractéristiques techniques, année, km, vendeur et annonce sans prix. Encodages, médianes et échelles ajustés sur le train.
- Le logit zéro utilise C = 1. Le modèle direct ajoute le log-prix standardisé, ses charnières −1/0/1 et son interaction avec l’absence de km. Les modèles à rapports proportionnels partagent les coefficients entre seuils. Les calculs de vraisemblance et les gradients sont vérifiés avant ajustement.
- Vraisemblance : Student à 5 degrés de liberté sur U = log prix. Position technique commune par marque/modèle/année et caractéristiques, décalages de classe et interactions classe × absence km, zéro comme référence. Deux échelles selon absence km. Pénalité moyenne 0,001 sur les coefficients communs et de classe, 0,01 sur leurs interactions. L-BFGS-B, 500 itérations, échelles logarithmiques bornées [−3,2]. Variante I0 sans interaction classe × absence, mêmes échelles. Les paramètres ne sont pas réglés sur les plis externes.
- Comparer I (posterior inverse), I0, prior seul, modèle direct ordinal de même famille avec log-prix et splines/interaction absence km, S9 et mélange fixe 50/50 S9/I sur négociables. Mélange direct 50/50 également. Diagnostic de sensibilité de I en tronquant U aux quantiles 1 %/99 % du train dans la seule vraisemblance. Toutes les classes candidates sont évaluées en log et normalisées par log-sum-exp. La médiane utilise la distribution empirique intra-classe du train. Aucune remise réelle en validation n’entre dans la prédiction.
- Contraste principal mélange inverse / S9. Contrastes secondaires inverse / direct, inverse / prior, inverse / I0, mélange inverse / mélange direct. Bootstrap apparié des cinq blocs de plis, 10 000 tirages graine 300320, Bonferroni sur cinq contrastes. Les blocs ont des apprentissages chevauchants et l’incertitude est descriptive. Aucun identifiant vendeur individuel consulté pour le bootstrap.
- Rapporter MAE globale et par pli, segments anciens négociables sans km, vendeur, statut et extrêmes de prix, scores de probabilité et calibration, densité conditionnelle et stabilité numérique. Sélection seulement avec gain ≥ 0,03, ≥ 4/5 plis favorables et intervalle corrigé entièrement positif.
- Pilote technique interne 80/20 du premier train externe, graine 300001. Mesurer coût, convergence et normalisation, sans sélectionner de paramètres sur la performance externe. Estimation prudente du coût complet = 1,2 × 5 × 1,6 × coût du pilote. Arrêt si estimation totale > 2 700 s ou échec numérique. Budget maximal 45 minutes, avec délai forcé du processus enfant et sauvegarde de chaque pli.

## Cadre

P28 suspendue, P29 clôturée. Préserver S9 et les partitions 8173/9029. Aucune soumission, opération Git ou P31. Données officielles locales uniquement.

## Amendement numérique avant évaluation externe

Le premier pilote s’est arrêté à 500 itérations de la vraisemblance Student. Les sources et le journal sont conservés dans `attempt_1`. Aucun résultat externe n’a été consulté. Le second passage utilise une mise à l’échelle diagonale de Fisher et au plus 1 500 itérations pour cette seule optimisation. La fonction objectif, les pénalités, les classes et les données restent identiques. Le délai du premier passage est déduit du budget total.
