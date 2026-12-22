# P101 — Point de reprise (pause demandée par Taoufiq, 19 décembre 2026)

## État à conserver

Le meilleur candidat final reste **P100**, MAE OOF **2.663339661979278** sur 5 000 annonces et deux seeds historiques (10 plis). Pas de nouveau candidat P101 validé au moment de la pause. Ne pas soumettre ni rejeter P100 sur la seule base de résultats P101 partiels. Aucune soumission Kaggle et aucune optimisation du leaderboard public. Pas de données externes, n_messages exclu, id/seller_id jamais prédicteurs (seller_id pour regroupements et exclusions).

Les scripts P101 et leurs sorties calculées sont dans p101_work/. P100 de référence (OOF, sélection, candidat et résultats) figure aussi dans l'archive. Les archives P92–P100, les CSV officiels et les caches historiques restent nécessaires pour réentraîner les familles associées. L'archive est incrémentale, pas une archive autonome incluant toutes les données.

**P101_status.csv et status.json** identifient précisément les plis complets et manquants au moment du snapshot. **P101_checkpoint_results.csv** contient les scores/poids par famille et segment, avec folds_done, baseline_mae, gains par seed et wins. Pour les familles incomplètes, les scores portent uniquement sur les plis disponibles ; ils ne doivent pas être comparés directement au MAE P100 global. Les variantes des familles complètes sont exploratoires, pas des résultats indépendants.

**Snapshot : 65/70 exécutions famille × pli terminées, plus audit de groupes terminé.**

## Diagnostic clé (P100/P101)

- 1 287 annonces d'âge >=12 ans (2019 − reg_year) OU sans km représentent 25.74 % du train et 45.18 % de la perte de P99. P100 MAE sur cette union : 4.692257.
- P100 explique déjà une grande partie du signal. Les résidus P100 de même ville ne révèlent pas de corrélation positive forte chez les particuliers flexibles : ne pas relancer un k-NN global. La périodicité spatio-temporelle simple n'a montré aucun signal résiduel positif notable.
- Les vrais km manquants restent inconnus. Une bonne reconstruction sur masquage artificiel ne permet pas de prétendre les avoir retrouvés.

## Expériences P101 et résultats établis

1. **latent.py**, 6 variantes, 10 plis : mixture de classes latentes conditionnelles aux covariables statiques. Vraisemblance jointe auxiliaires observés, présence/absence des variables, zéro structurel, sévérité positive censurée. La posteriori de classe est calculée sans la cible query. Les variantes globales perdent ; chez les 471 véhicules âgés avec km connu, latent4 (poids 0.30) apporte un gain global de 0.002815, 7/10 plis, positif sur les deux seeds. Non sélectionné à ce stade.
2. **mnar.py**, 5 variantes, 10 plis : classes de km annuel (0, 0–3k, 3–7k, 7–12k, 12–20k, >20k), prior conditionnel crossfit, intégration des classes manquantes et tilt de mécanisme de non-réponse. Les variantes globales perdent systématiquement face à P100 ; meilleur mélange global à 10% environ -0.018883 MAE (gain négatif). Ne pas recommander cette imputation comme nouveau prédicteur direct.
3. **Diagnostic de masquage artificiel** (mileage connu, 8 368 lignes répétées deux seeds) : prior marginal logloss 1.534, MAE annuelle 4 772.8 km ; prior conditionnel logloss 1.282, MAE annuelle 3 954.0 km. Sur masque MAR artificiel (1 899 lignes), marginal 4 428.9 contre 3 673.6 km ; sur masque MNAR synthétique favorisant hauts km (2 315 lignes), prior conditionnel 4 842.6 contre 4 551.7 km avec tilt mnar_raw_flex. Cela prouve une meilleure reconstruction dans ce scénario artificiel, pas un mécanisme MNAR identifié sur les vrais manquants. Voir masking_summary.csv et les diagnostics par pli.
4. **jointfield.py**, 10 variantes (5 géométries / modèles, 2 gates), 10 plis terminés : champ spatial joint à zéro structurel et sévérité positive censurée, variance conditionnelle, éventuelles anomalies auxiliaires. Ellipses et zones à bords souples. Premier signal intéressant sur professionnels négociables et véhicules âgés km connu. Les dix plis sont disponibles. Le mélange global joint_zone à 10 % atteint 2.661061 (gain 0.002279, 8/10 plis, gains par seed 0.002188 et 0.002370), ce qui reste exploratoire. Les modèles à 1000 itérations peuvent atteindre le plafond, vérifier JSON de convergence.
5. **anchorcal.py**, 14 variantes, 10 plis : proxy P100 de référence reconstruit partiellement (S/T de fieldgate P100 + prédictions LAD/hard crossfit par vendeur), calibration offset-logit de la CDF, LAD et critic de risque. Le meilleur complément stable chez dealers flex est compact_lad_relative à 30% : gain global 0.002126, 7/10, deux seeds positives. Les variantes de calibration globale sont quasi neutres ou instables. Le proxy n'est PAS le P100 exact et les features historiques ne sont pas intégralement imbriquées.
6. **quantfield.py**, 4 variantes, 10 plis : pinball directement sur quantile conditionnel positif tau=(0.5-p0)/(1-p0), gate zéro crossfit et champs modulés. Aucun gain global robuste ; ne pas relancer aveuglément ce modèle.
7. **pitfield.py**, 3 variantes, 10 plis terminés : champ spatial de correction log-odds de CDF centré sur proxy P100. Première tentative a échoué par import CUTS absent ; corrigé, essais relancés. Ne pas considérer l'erreur d'import comme résultat modèle négatif. Le log initial est préservé.
8. **targetfield.py**, 2 variantes, 5/10 plis : joint field avec poids 3 pour dealers flex ou véhicules âgés km connu, entièrement préservé. Ne pas sélectionner avant dix plis.
9. **groupaudit.py** : audit sur nouvelle partition GroupShuffleSplit fixée (seed 1012026), 4 103 références, 897 requêtes, zéro vendeur partagé. Comparaison de modèles raw-only, PAS de P100 (ces anciennes bases supervisées ne sont pas reproductibles directement sur ce split). Ce n'est pas un nouvel échantillon indépendant car les labels ont servi aux campagnes historiques. Audit terminé : MAE raw-only separate gate field 3.047113, joint gauss 3.082450, joint zone 3.087093. Chez les dealers, respectivement 3.282751, 3.396471 et 3.339328. Le champ conjoint ne gagne pas sur ce split. Ce n’est pas une comparaison avec P100.

## Reprise exacte

1. Restaurer P92–P100, puis extraire ce ZIP sans modifier les chemins de fichiers.
2. Vérifier l'état vivant du dossier : les jobs déjà lancés pourraient avoir produit davantage de sorties après le moment du snapshot, mais l'environnement ou les processus ne sont pas garantis persistants.
3. Exécuter python p101_work/checkpoint_eval.py pour constater l'avancement réel ; utiliser python p101_work/resume.py --family all pour ne recalculer que les plis manquants (les sorties existantes alignées et valides sont ignorées). Si les calculs originaux tournent encore, ne pas les dupliquer. Pour un budget limité, terminer uniquement les cinq plis manquants de targetfield (seed 84471614, plis 1–5).
4. Comparer uniquement les familles terminées sur les 10 plis. Analyser les gains par segment, les deux seeds et le bootstrap vendeur apparié sur les 5 000 uniques. Ne retenir qu'une règle qui apporte un gain cohérent, avec impact limité hors segment. Vérifier tout nouveau candidat test (3 000 lignes, ordre officiel, finitude, parité de replay).
5. Si aucun gain solide, conserver P100. Objectif de saut majeur : >0.10 MAE ; ni reconstruction km seule ni mixture latente seule n'ont atteint cette cible. Ne pas promettre un score public. Ne pas ajuster sur le leaderboard.

**Limites** : les 10 plis historiques contiennent les mêmes observations sous deux seeds ; les plis externes ne sont pas totalement seller-disjoint. Les features héritées et les proxies de calibrage interne ne sont pas entièrement nested. Toute sélection sur ces validations reste exploratoire. groupaudit est une nouvelle partition seller-disjoint de mêmes données, non un jeu de confirmation indépendant du processus historique.

**À la reprise, priorité à l'exploitation du nouveau champ conjoint sur le zéro structurel, à la calibration CDF conditionnelle et aux anciens véhicules avec kilométrage présent ; ne pas réentraîner les 60 plis complets de latent, mnar, anchorcal, quantfield, jointfield et pitfield.**
