# P58 · Corrections résiduelles imbriquées

## Préenregistrement

P53 utilisait une médiane spatiale fixe de résidus internes, P55 une régression économique fortement pénalisée, sans correction directionnelle ni sélection interne d’amplitude. P57 mesurait le signe sans corriger la remise. P58 teste deux corrections distinctes sur S11.

Diagnostic préalable sur les probabilités P57 archivées, pour les deux protocoles. Mesurer l’AUC conditionnelle parmi les résidus non nuls sur S11 >0, puis >0,3, et séparément hors des remises observées exactement 0 ou 0,3. Ces derniers filtres utilisent la cible à des fins descriptives uniquement. Les résultats ne changent pas les variantes préenregistrées.

Pour les cinq plis aléatoires 220319 et les cinq plis GroupKFold vendeur, réutiliser les S11 externes P57. Les résidus internes proviennent du quart de calibration P53 pour l’aléatoire. Pour le groupé, reconstruire S11 sur les trois quarts du train externe avec le même GroupShuffleSplit que P57. Les références de prix et variables sont construites exclusivement sur ce sous-train. Aucun résidu OOF global ne sert à l’apprentissage.

Sur la calibration interne, trois sous-plis (KFold ou GroupKFold vendeur selon le protocole) produisent les prédictions hors sous-pli des corrections. Direction : GBM P57, correction = a × [p(positif) − p(négatif)], a dans {0 ; 0,5 ; 1 ; 2 ; 4}. Médiane : régression quantile 0,5 avec pénalité L1 alpha=0,05 sur un petit jeu de variables numériques standardisées, correction = a × médiane prédite, a dans {0 ; 0,25 ; 0,5}. Les variables sont S11, écart de prix, année, km manquant, puissance, photos, vendeur professionnel, coordonnées et nombre de champs manquants. Les transformations sont ajustées dans chaque sous-pli.

Choisir a séparément par MAE interne, à égalité préférer la plus petite amplitude. Réapprendre la correction sur toute la calibration interne et l’appliquer au pli externe, avec bornage [0,100] et prix fermes inchangés. Les probabilités externes du GBM peuvent être réutilisées de P57 après contrôle de parité. Aucune sélection sur les scores externes.

Rapporter MAE, gains par pli et segments, intervalles bootstrap appariés vendeur 5 000 tirages, avec correction de trois comparaisons. Les résultats sont exploratoires, les plis ayant déjà été utilisés. Les graines 8173 et 9029 restent exclues. Budget total 1 200 s, sauvegarde par pli et arrêt au plafond.

## Correction technique avant lecture des résultats externes

Le premier passage calculait la MAE interne avant bornage et sans masque des prix fermes. Les sorties de ce passage ne sont pas valides pour sélectionner les amplitudes. Les sorties corrigées sont enregistrées dans `validated/`. La sélection y applique exactement le bornage et le masque de la prédiction finale. Aucun résultat externe n’a servi à cette correction.

La première synthèse utilisait deux comparaisons pour Bonferroni. La synthèse finale applique les trois comparaisons annoncées, de façon conservatrice. La première synthèse est conservée pour traçabilité.
