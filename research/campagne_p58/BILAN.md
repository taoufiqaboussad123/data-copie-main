# P58 · Corrections directionnelle et médiane

## Décision

Conserver S11, référence Kaggle à **2,90427**. La correction directionnelle améliore légèrement la MAE dans les deux validations, mais les intervalles corrigés globaux couvrent zéro. La correction médiane apporte au plus un gain très faible et non reproduit en validation aléatoire. Aucun nouveau candidat confirmé.

## Signal après exclusion des frontières

Le [diagnostic préalable](frontieres.json) utilise les probabilités GBM P57 déjà calculées. Pour S11 >0,3, l’AUC conditionnelle du signe vaut 0,5600 en aléatoire et 0,5532 par vendeur. Après retrait supplémentaire des **remises observées** à 0 et 0,3, elle vaut 0,4579 et 0,4595. Sur les anciens négociables sans km, les valeurs correspondantes sont 0,5402 / 0,5709 puis 0,4708 / 0,5107. Le signal dépend fortement des masses de cible dans ce sous-échantillon. Ce filtrage après observation ne constitue pas une règle utilisable à la prédiction et ne démontre pas une absence générale de signal.

## Validation

Le [protocole](PROTOCOLE.md) fixe deux corrections séparées. La direction utilise p(positif) − p(négatif) du GBM P57. La médiane utilise une régression quantile L1 avec pénalité 0,05. Les amplitudes sont choisies par MAE sur trois sous-plis internes, puis les modèles sont réappris sur la calibration interne. Les prédictions S11 de calibration sont hors du train qui les a produites. En validation vendeur, les sous-plis internes sont aussi groupés. Les probabilités P57 ont été reproduites exactement sur les dix plis. Les prix fermes restent inchangés et les prédictions sont bornées.

P53 lissait des résidus de voisinage sans amplitude apprise. P55 utilisait une correction économique fixe, surtout annulée par sa pénalité. P58 sélectionne l’amplitude sur des prédictions internes hors sous-pli. S11 interne est entraîné sur un sous-ensemble plus petit que S11 externe, ce qui peut limiter le transfert.

## Résultats

| Validation | S11 | Direction | Gain | Médiane | Gain |
|---|---:|---:|---:|---:|---:|
| Aléatoire | 2,990842 | 2,983239 | +0,007602 | 2,990842 | 0 |
| Par vendeur | 3,030942 | 3,025129 | +0,005813 | 3,029939 | +0,001003 |

Les IC bootstrap vendeur corrigés par Bonferroni pour trois comparaisons valent [−0,00120 ; +0,01605] et [−0,00241 ; +0,01354] pour la direction. Pour la médiane, ils valent [0 ; 0] et [+0,00042 ; +0,00166]. L’effet groupé de la médiane est concentré sur le pli 3. Ce sont des intervalles conditionnels aux prédictions et aux plis déjà explorés.

Les gains directionnels par pli sont +0,00717 / −0,00288 / +0,02666 / +0,00298 / +0,00408 en aléatoire et +0,01025 / +0,00008 / +0,02036 / −0,00845 / +0,00682 par vendeur. Sur les 492 anciens négociables sans km, le gain directionnel vaut +0,01825 [−0,01095 ; +0,04707] et +0,02234 [−0,00811 ; +0,05123]. La direction dégrade les lignes avec S11 nul de 0,02142 et 0,00760 point, tout en améliorant celles au-dessus de 0,3 de 0,02173 et 0,01279. Ces segments sont descriptifs.

Les amplitudes directionnelles sont 1 / 1 / 1 / 0,5 / 1 en aléatoire et 0,5 / 1 / 0,5 / 1 / 1 par vendeur. La médiane choisit zéro sur quatre plis aléatoires et trois plis groupés. Aucun poids n’a été sélectionné sur les scores externes.

## Traçabilité

Le premier passage calculait la perte interne avant bornage et sans masque des prix fermes. Ses sorties de premier niveau restent dans ce dossier comme passage invalide. Seul `validated/` alimente [results.json](results.json) et [les OOF](oof_aligned.npz). La première synthèse à deux comparaisons est conservée dans [results_initial_bonferroni2.json](results_initial_bonferroni2.json), puis recalculée avec trois comparaisons comme préenregistré. Aucun modèle n’a été ajusté à partir des résultats externes.

Le passage principal a duré environ 720 s de temps écoulé, la reprise chevauchant son exécution. Le budget total de 1 200 s a été respecté. Dans une copie propre, lancer `python -B -m research.campagne_p58.diagnostic_frontieres`, `python -B -m research.campagne_p58.run`, puis `python -B -m research.campagne_p58.analyze`. [Code](worker.py) · [Exécution](execution.json) · [Reprise](recovery_execution.json).

Seules les données officielles ont été utilisées. S11 et les partitions de confirmation 8173 et 9029 sont préservés. Aucune soumission ni opération Git.
