# P23 · valorisation hiérarchique et incertitude

## Préenregistrement

S8 reste la référence Kaggle à 3,04037. P22 est une candidate secondaire prometteuse, non confirmée. Ses cinq OOF restent dans `campagne_p22/fold_*.npz`. Les graines 8173/9029 restent réservées. Données officielles uniquement, aucun modèle préentraîné, envoi, opération Git ou P24.

## Configurations fixées

Les cinq plis externes sont ceux de P22, KFold mélangé 220319. Réutiliser uniquement son OOF S8 comme témoin et pour conserver les branches historique et diversifiée. Dans les candidats, modifier seulement la branche A/B de S8. Ses 50 % sont remplacés par la branche correspondante. Les deux autres branches restent à 25 % chacune. Vérifier la parité de la branche A/B historique avec le finaliseur canonique sur le premier pli.

1. S8 inchangé.
2. Valorisation hiérarchique. Remplacer les deux variables A/B de la branche dédiée par des estimations Ridge régularisées, avec bases de dépréciation, effets marque–modèle, motorisation–carburant et kilométrage relatif à l’année. Cibles `log(P)` et `-log(1-Y/100)` sur le seul apprentissage. La somme A+B estime l’écart au prix net, sans rendre observable la valeur intrinsèque.
3. Même branche avec dispersion conditionnelle, instabilité entre ajustements et qualité des comparables comme entrées supplémentaires.
4. Variante 3 avec écart A+B rétréci vers sa moyenne d’apprentissage selon une fiabilité estimée. La composante A est conservée, B absorbe le rétrécissement.
5. Mélange fixe à 50/50 de S8 et de la variante 3, prioritaire car elle teste les indicateurs sans imposer une règle de rétrécissement.

La branche A/B garde ses paramètres HGB, ses graines, son correcteur et son découpage interne S8. Tous les auxiliaires sont reconstruits dans chaque apprentissage externe et interne du correcteur. La valorisation des lignes d’apprentissage est hors pli. Les transformations de query ne consultent jamais sa cible.

## Incertitude

Dans chaque sous-apprentissage, trois répétitions de KFold à trois plis produisent des erreurs de valorisation hors pli. Une variance résiduelle conditionnelle, régularisée vers des groupes plus larges, estime une dispersion naturelle résiduelle approximative après soustraction de la variance estimée de la moyenne des trois prédictions. Ce calcul ne sépare pas parfaitement bruit, spécification et incertitude. L’écart-type des prédictions des neuf ajustements mesure séparément la sensibilité aux partitions. Les comparables utilisent marque, modèle, année, moteur, carburant et km disponibles, sans cible. Les groupes absents se replient sur marque puis global.

La fiabilité est `s²/(s² + u² + d²/(1+n_eff))`, où `s²` est la variance du gap OOF du sous-apprentissage, `u²` l’instabilité, `d²` la dispersion résiduelle régularisée et `n_eff` le nombre de comparables pondéré. Aucun paramètre n’est réglé sur les plis externes. Les échelles et pénalités sont fixées dans le code avant calcul.

## Décision

MAE globale et par pli, segments rares, anciens, km absents, sans comparables, calibration des intervalles de valorisation et corrélation des résidus avec S8. Un candidat passe seulement si gain ≥ 0,03 point, au moins quatre plis favorables et borne basse positive de l’IC simultané à 95 %. Bootstrap apparié par vendeur, 5 000 tirages, graine 230320, correction max-|t| sur les quatre contrastes contre S8. Les segments sont descriptifs. Budget maximal 50 minutes, arrêt si dépassé. Ne pas promouvoir un candidat sur une exécution incomplète.
