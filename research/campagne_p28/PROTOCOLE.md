# P28 — H1, préenregistrement

## Référence et contrôle

[Phase 0](phase0.json) vérifie les empreintes S9 et reconstruit exactement le CSV depuis les sorties archivées. Sur les plis 220319, le témoin opérationnel est 0,75 S8 + 0,25 P22 partagé, MAE 3,0999196723. P26 adaptatif vaut 3,0940286853 et répond à une autre question. Alpha 1,5 sélectionné sur le train complet fait coïncider P25-bis et S8 à 3,55e−15 près. Aucun estimateur S9 sérialisé n’est disponible. Les archives historiques restent intactes.

## Hypothèses et ablations

Reprendre les cinq plis de développement 220319. Pour chaque train externe, trois sous-plis KFold mélangés de graine 280000 + pli. Reconstruire S8 et P22 sur chaque sous-train pour les lignes internes retenues. Les graines de recettes sont déterminées par le code. P22 conserve ses têtes historiques, ses paramètres et son tri de quantiles.

Pour calibrer sans voir la cible d’une ligne interne, reconstruire P22 dans deux sous-plis du sous-train interne, graine 281000 + 10 × pli externe + indice interne. Ajuster sur ces seules prédictions hors pli une régression logistique régularisée des logits de p0 et pm, la seconde sur Y > 0, C = 1. Corriger chaque quantile trié par le quantile du résidu correspondant sur Y > 0,3, puis trier et borner à nouveau. Les calibrateurs ne sont jamais ajustés sur les réponses du pli externe. Au niveau externe, les ajuster sur les sorties internes hors pli, puis les appliquer à P22 entraîné sur tout le train externe. Contrôler la parité de P22 brut avec les archives externes.

Pour S9 fixe m, définir x = min(m,20)/10 et L = p0 + (1−p0)pm. Pour les négociables, ajuster d = β0 + β1 x + β2(L−0,25) + β3 x(L−0,25) par MAE moyenne + 0,01‖β‖², selon le plan H1. Le témoin limité utilise β0 + β1 x. Borner d à ±2 à l’inférence, puis la remise à [0,100]. Les prix fermes gardent m. Utiliser le dual convexe borné et vérifier l’écart primal-dual.

Comparer S9 fixe, calibration des probabilités seules, calibration des quantiles seule, les deux calibrations, correction limitée, intégration de L brut, combinaison calibration + intégration, témoin limité calibré et mélange fixe 50/50 de S9 avec la combinaison. La calibration seule remplace uniquement la médiane P22 dans le mélange 75/25. La combinaison applique la correction au mélange calibré. Aucun réglage de poids.

## Évaluation

MAE globale, par pli, gain après retrait de chaque pli, segments vendeur, statut, ancienneté, km et tranches de L. Mesurer Brier et fréquences des masses ainsi que couverture des quantiles sur Y > 0,3. Les résidus signés valent Y − prédiction. Comparaisons appariées à S9 et contrastes combinaison contre calibration seule et intégration seule, intégration contre témoin limité. Bootstrap apparié des cinq blocs de plis, 10 000 tirages, graine 280320, correction Bonferroni sur les contrastes prévus. Cinq blocs qui partagent des données d’apprentissage donnent une incertitude descriptive fragile. Aucun identifiant vendeur n’est consulté.

Critères demandés par l’équipe, gain ≥ 0,03, au moins 4/5 plis favorables et intervalle corrigé positif. La règle d’arrêt H1 d’Astra à 0,010, gain additionnel positif contre le témoin limité et stabilité au retrait d’un pli, est également rapportée. Un gain inférieur à 0,03 reste au plus secondaire. Budget 3 300 secondes au total, arrêt avec sauvegarde des plis terminés. Aucune consultation des partitions 8173/9029, aucun envoi, Git, H2 ou H3.

### Amendement de coût, avant tout résultat externe

Une première exécution a été arrêtée après un seul sous-pli interne, sans pli externe évalué ni fichier de résultat. Ce sous-pli, qui contenait deux reconstructions P22 pour calibrer, a pris environ 250 secondes. Trois sous-plis par train externe dépasseraient le budget. Le calcul restant est plafonné à 2 950 secondes après une marge prudente de 270 secondes.

Pour terminer les cinq plis externes, utiliser deux sous-plis KFold (graine 280000 + pli) par train externe. Dans chacun, garder les deux sous-plis distincts qui produisent les prédictions P22 hors pli servant à calibrer. Les têtes, calibrateurs, décisions et corrections restent strictement imbriqués. Le jeu interne de correction est plus petit et la sélection des coefficients plus variable. Cette limite sera rapportée. Aucun score externe n'a été consulté pour cet amendement.

### Exécution et correction après arrêt

Le plafond effectif du second passage dans le code exécuté était de 2 920 s, plus prudent que les 2 950 s annoncées ci-dessus. Un seul pli externe a été sauvegardé. Le code exécuté est conservé dans `run_executed.py`. Après examen des segments, la version `run.py` restaure la prédiction S9 sur les prix fermes pour toutes les variantes, conformément à H1. Les sorties brutes sont conservées. L’analyse corrigée applique cette même règle sans nouvel entraînement.
