# P106 — Auto-supervision multi-vues, profil de stock, nouvelle validation par vendeur

## Décision

Conserver P104 Transductive (OOF historique 2.6280239488, public communiqué 2.67968; rang 5 à la dernière capture), et P104 Inductive (OOF 2.6351870455). **Aucun nouveau candidat P106 ni soumission.** Le meilleur gain historique P106 est inférieur à .001; il ne satisfait pas le seuil P105. P106 s'appuie encore sur une ancre P104 de référence approximative. L'utilisateur a confirmé ne pas avoir exécuté p106_capture_cdf.py; la parité P91 n'est donc pas résolue. LightGBM absent du runtime, aucune reconstitution exacte n'est revendiquée.

## 1. Comparaison historique des 10 plis

38 colonnes de prédiction distinctes, 1710 configurations de mélange et de segment. Les deux partitions contiennent les mêmes 5000 cibles, les groupes vendeurs ne sont pas disjoints entre train/validation extérieure historique.

- **Auto-encodeur masqué par vues** : 6 familles de variables (technique, prix/km, équipements, lieu/temps, publication/vendeur, disponibilité). Un réseau numpy de faible rang reconstruit les vues cachées, avec perte de reconstruction robuste. PCA de 40 composantes + 18 erreurs de reconstruction. Aucune cible discount dans le préentraînement. Version inductive sur 4000 références, version transductive sur 8000 covariables officielles; les features références inductives sont reconstruites par réseau entraîné sur ces mêmes covariables; aucun label n'y entre, mais pas de crossfit interne AE.
- **Profil du stock vendeur** : 70 résumés de covariables des autres annonces du vendeur (moyennes, rangs, anomalies, proportions, composition et évolution temporelle), sans remise ou encodage d'identité individuel. seller_id uniquement clé de regroupement pour ces agrégats. Chaque ligne elle-même exclue. 129 vendeurs professionnels train, 1176 annonces professionnelles test, 1175 (99.915 %) ont un vendeur présent dans le train; chaque particulier est unique, pas de stock observable. Ce constat ne prouve pas l'existence d'un signal discount. Inductif et transductif comparés; pas de gain global. P51 avait déjà étudié le rang prix dans le stock, P106 élargit les agrégats.
- **Apprentissage de médiane et CDF** : comparaisons LAD/CDF avec mêmes entrées historiques, avec ou sans nouvelles variables, et tête spécifique aux professionnels; recalibration neuronale monotone des logits CDF (pente positive), 20/45/70 epochs, avec et sans représentation AE. Pas d'amélioration globale.
- Meilleur gain I : .00091056 (contrôle sans nouveau signal, professionnels négociables km connu, poids .3, 5/10, IC bootstrap [-.000929 ; .002958]).
- Meilleur gain T : .00078413 (AE CDF, professionnels négociables km manquant, poids .3, 7/10, IC [-.001862 ; .003603]). 224 annonces. Gain non confirmé.

## 2. Validation groupée indépendante du pipeline historique

Un registre fixe GroupKFold(5, shuffle=True, random_state=106) a été gelé avant entraînement. 5 000 observations, plis 1342, 926, 863, 1104, 765. Aucun vendeur commun à train/validation d'un pli. Tous les modèles appris à partir des seules références extérieures; pas de features supervisées P104. Le contrôle comprend modèle hurdle HGB à deux atomes et neuf quantiles de queue, modèle censuré à location/échelle, caractéristiques du véhicule, géographie et comparables du marché. Comparaison à pool des distributions, non mélange des médianes. Version T utilise en plus le préentraînement/stock sur 8000 covariables officielles, sous réserve du règlement.

| Variante | MAE GroupKFold |
|---|---:|
| Pool contrôle hurdle + censuré | 3.139621 |
| Pool + AE inductif | 3.140789 |
| Pool + AE/stock transductif | 3.145088 |
| Censuré + AE inductif | 3.191164 |
| Censuré contrôle | 3.205523 |
| Hurdle contrôle | 3.270658 |
| Hurdle + AE inductif | 3.289161 |
| Hurdle + AE/stock transductif | 3.331003 |

La seule amélioration du modèle censuré pris isolément (+.014359) ne domine pas le pool. Sur le pool, ajout AE I -0.001169, deux plis gagnés sur cinq, IC conditionnel [-.020791; .018615]. La partition est nouvelle, mais tous les labels avaient déjà été utilisés dans les campagnes historiques : pas une nouvelle population de confirmation indépendante. **Ne pas comparer 3.139621 à 2.628024 comme si le protocole et le modèle de référence étaient identiques.** P104 n'a pas été réentraîné sur ces plis. Les CDF complètes de ce nouveau modèle indépendant sont sauvegardées ; ce ne sont pas les CDF historiques P83/P22.

## 3. Diagnostic non imbriqué de l'ancre P104 authentique (OOF)

Les vrais OOF P104 de l'autre seed servent à ajuster une méta-correction sur groupes de référence disjoints, évaluation sur la seed opposée. Contrairement à la validation imbriquée, les modèles historiques qui produisent les prédictions méta-train peuvent avoir appris avec des cibles méta-validation. Cela peut induire une dépendance et une fuite indirecte. Ce diagnostic ne valide pas une soumission. Les variantes comprennent LAD, CDF, HGB résiduel et mélange softmax covariable-dépendant de 11 anciens experts. Meilleur gain apparent .00031050 (HGB absolu à poids .2, 6/10) ; mélange des experts perd. Donc aucun indice d'un gain majeur avec cette calibration, même sur ce diagnostic non rigoureux. Premier lancement échoue sur déballage de cached_arrays, corrigé et réexécuté intégralement; les deux sorties sont présentes et auditées.

## 4. P107 — benchmark Codex local

Deux prérequis :
1. exécuter dans le dépôt historique le script P105 p106_capture_cdf.py avec LightGBM et contrôle de parité; en cas d'échec conserver diagnostic, ne pas contourner;
2. nouveau modèle distinct : benchmark CatBoost médiane et TabPFN local (si modèles préentraînés autorisés et licence/accès compatibles; aucune API cloud et aucune donnée externe). Script p107_foundation_benchmark.py syntaxiquement validé et matrice de préparation testée sur 120 annonces, mais **entraînement des modèles non exécuté** ici car dépendances absentes.

Exemple depuis racine (PowerShell avec l'interpréteur du venv approprié ; adapter uniquement le chemin du train) :
`python deliverables/P106/p107_foundation_benchmark.py --train data/train.csv --group-folds deliverables/P106/group_folds.json --out p107_results_group --model both --allow-pretrained --device cuda --pilot`

N'activer --allow-pretrained qu'après vérification du règlement. Sinon --model catboost sans ce drapeau. Le script utilise la médiane directe TabPFN et architecture hurdle : P(Y=0), P(Y<=.3), quantiles conditionnels de queue, médiane de la loi. Pilote plis 1/3, puis même commande sans --pilot. Résultats scores.json, config.json, fold_*.csv. Comparer à P106_grouped_oof.csv SUR LES MEMES IDs. Si gain intéressant, évaluer les deux seeds historiques en utilisant --historical-oof deliverables/P104/oof_P104_84471613.csv puis seed 84471614 dans un autre dossier --out, comparer directement P104T sur mêmes plis. Pas de candidat test ni soumission dans ce script. Les sources documentaires officielles d'API : https://github.com/PriorLabs/TabPFN/blob/main/examples/tabpfn_for_regression.py et https://catboost.ai/docs/en/concepts/loss-functions-regression.

## Contrôles
Indices, IDs, targets et baselines correspondants vérifiés; finite checks. Données officielles seules. n_messages exclu; id seulement alignement/exclusion de la ligne; seller_id groupage/exclusion et agrégation covariable explicite. Pas d'optimisation sur classement public. Les transductions ne sont acceptables que si autorisées. Résultats, scripts, logs, CDF du modèle groupé et caches inclus. Les expériences exploratoires ne sont pas des gains confirmés.
