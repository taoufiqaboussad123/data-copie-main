# P73 — Confirmation de P55 + P48

Graines externes fixées avant calcul 730001 et 730002, cinq plis KFold
mélangés chacune. Aucun réglage sur ces résultats. Les références locales
P72 ont déjà servi à sélectionner les règles. Les graines nouvelles
répartissent les mêmes annonces et ne fournissent pas un nouvel échantillon.

S11 est reconstruit dans chaque apprentissage selon P46, avec les graines
internes et paramètres de cette recette inchangés. Les cibles externes sont
masquées. P55 signifie P54 restreint aux négociables de 2011 ou avant sans
km, comme P72. P48 désigne les zones radiales par ville, sans densité.
Les corrections sont calculées sur le seul train externe, puis additionnées
comme dans P72, avec bornage individuel puis final à [0,100].

Comparer S11, S11 + P55, S11 + P48, et leur combinaison. Rapporter les
MAE, gains par pli et segment, et les six comparaisons par graine. Bootstrap
apparié par vendeur, 10 000 tirages, graine 730073. Correction Bonferroni
sur les 12 comparaisons par graine et les 6 sur la moyenne des pertes des
deux graines. Les lignes d’un même vendeur restent groupées pour les deux
découpages. Intervalles segmentaires descriptifs.

Confirmation proposée si la combinaison gagne sur S11 sur les deux graines,
sur au moins 4/5 plis par graine, et si les intervalles corrigés du gain
contre S11 sont positifs pour les deux graines. Examiner aussi le gain
supplémentaire contre chaque correction seule. Aucun envoi ni préparation S12.

Budget total maximal 40 minutes, affinité CPU limitée à 50 %, un fil par
bibliothèque numérique. Arrêt si budget épuisé ou contrôle de parité échoue.
Sauvegarde par pli, sans écraser les anciennes références.
