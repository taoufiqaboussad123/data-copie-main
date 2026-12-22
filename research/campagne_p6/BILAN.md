# P6 · Référence Kaggle et écran de recherche

**État au 14 décembre 2026.** La nouvelle référence officielle Kaggle est la cinquième soumission `decote_net` : **MAE Kaggle 3,07324, rang 8, cinquième soumission**. Le meilleur score antérieur était 3,31446, soit une amélioration rapportée de 7,28 %. La MAE locale confirmée reste 3,20607 sur P3. Le score Kaggle et le classement sont ceux communiqués par l’équipe; le fichier envoyé et le bundle sont identifiés par empreintes dans [le manifeste de référence](../../models/references/kaggle_submission5_decote_net_20261214/reference_manifest.json).

Le modèle et le CSV de la cinquième soumission ont été préservés, sans copie, déplacement ni modification. Aucun nouvel envoi Kaggle n’a été réalisé.

## Résultat de P6

Deux hypothèses prioritaires du rapport P5 ont été testées sur les mêmes deux plis inédits de développement, graine **424242**, contre le `decote_net` exact reconstruit dans le même calcul. Les plis **8173 et 9029** restent réservés et n’ont pas été consultés. Chaque remise externe a été masquée avant tout ajustement. Les cibles de validation et tous les estimateurs auxiliaires restent à l’intérieur de leurs plis; aucune variable `n_messages`, donnée externe ou modèle préentraîné n’a été utilisé.

| Expérience | Pli 1 : baseline → candidat | Pli 2 : baseline → candidat | MAE moyenne baseline | MAE moyenne candidat | Gain moyen | Temps d’écran |
|---|---:|---:|---:|---:|---:|---:|
| Dispersion de remise par vendeur, rétrécie par type | 3,33588 → 3,41770 | 3,06842 → 3,17081 | 3,20215 | 3,29425 | **−0,09210** | 59,6 s |
| Correcteur conditionnel vendeur × écart de valeur × complétude | 3,33588 → 3,34378 | 3,06842 → 3,07730 | 3,20215 | 3,21054 | **−0,00839** | 66,6 s |

Un gain positif signifie que le candidat réduit la MAE. La première hypothèse perd nettement sur les deux plis; elle est arrêtée. La deuxième perd légèrement sur les deux plis. Ce petit écart ne justifie pas de validation complète. **Le meilleur candidat reste `decote_net` à 3,20607 en validation P3 et 3,07324 sur Kaggle.** Les moyennes de cet écran ne sont pas directement comparables à la MAE P3 : la graine et les lignes évaluées diffèrent.

## Méthodes et interprétations

### A. Dispersion des remises par vendeur

À l’intérieur de chaque pli externe, une estimation rétrécie de l’écart-type des remises négociables d’un vendeur a été calculée à partir des seules autres annonces de vendeurs accessibles dans le train. La variance propre au vendeur est rétrécie vers celle de son type, avec un poids préalable de 10 degrés de liberté. Le logarithme de cet écart-type et le logarithme du nombre d’autres annonces ont été ajoutés au correcteur de résidus; paramètres du modèle et graines du correcteur inchangés.

Malgré une association descriptive entre variabilité vendeur et erreurs historiques P5, la variable n’améliore pas les prédictions hors pli. La dispersion brute par vendeur reflète probablement aussi les différences de véhicules et de prix, ou demeure trop instable après retrait de l’annonce évaluée. Ne pas confirmer cette variante.

### B. Correction résiduelle conditionnelle

Le correcteur de résidus inchangé a reçu des variables décrivant le type de vendeur, le nombre et l’ancienneté de ses annonces, la vérification du téléphone, les absences de kilométrage et de version, ainsi que des interactions de ces états avec l’écart entre prix affiché et prix net estimé. Les variables d’interaction ont été calculées sans cible et les statistiques d’acheteur restent exclues.

La légère baisse de performance, de même signe sur les deux plis, indique qu’ajouter des interactions à la correction ne transforme pas le signal descriptif en gain prédictif. La hausse d’erreur observée dans les catégories à fort écart de valorisation n’était donc pas suffisante pour justifier ce correcteur.

### C. Piste laissée en attente

La calibration à partir du désaccord entre ajustements OOF n’a pas été testée. Son signal descriptif P5 était modéré (désaccord moyen de 1,38 point dans le top 5 % d’erreurs contre 0,95 ailleurs), tandis qu’elle nécessite plusieurs ajustements supplémentaires. Après deux écrans négatifs, son potentiel ne justifie pas son coût immédiat. Les anciennes expériences d’ensembles simples restent négatives; cette piste n’en serait pas une répétition exacte, mais devrait d’abord avoir une validation économique bien définie.

## Validation, budget et fichiers

- Les deux variantes utilisent exactement les plis de développement 1 et 2 de la graine 424242; les références partagent les mêmes prédictions de base et le même correcteur d’origine.
- Les remises des plis externes sont remplacées par des valeurs manquantes dans les objets consultés par les modèles puis restaurées après calcul.
- Le baseline du premier pli a été rejoué avec le comparateur gelé P3 `temoin.compare(..., dec.ridge, dec.arms)['decote_net']`; différence maximale entre prédictions : **0,0**. Voir [contrôle de parité](baseline_parity.json).
- Les plis P3 731/1907 servent uniquement de diagnostics historiques. Ils ne servent pas à sélectionner P6. Les partitions 8173/9029 restent non utilisées et réservées à une confirmation après gel d’un candidat réellement amélioré.
- Les deux écrans valides ont pris environ **2 min 06 s** de temps modèle cumulé; le contrôle de parité a pris 46,5 s. La piste de désaccord, plus coûteuse et de priorité moindre, est différée.
- Les deux variantes négatives sont conservées avec leurs scripts, tableaux et prédictions : [dispersion vendeur](screen_seller_volatility.csv), [correction conditionnelle](screen_conditional_residual.csv). Scripts reproductibles : [seller_volatility.py](seller_volatility.py), [conditional_residual.py](conditional_residual.py).
- Les essais P6 n’ont modifié ni les archives P3/P4/P5 ni [le bundle de soumission 5](../../models/decote_net_submission5_20261213.joblib) ni [son CSV](../../submissions/submission5_decote_net_20261213.csv).

## Décision

Conserver la cinquième soumission comme référence officielle Kaggle et `decote_net` comme meilleur modèle local. Aucune nouvelle hypothèse P6 testée ne mérite une confirmation sur 8173/9029. Pour la suite, il faudra trouver une information réellement nouvelle dans les variables autorisées avant d’augmenter le coût des validations. Le score du leaderboard public ne sera pas utilisé pour régler le modèle.
