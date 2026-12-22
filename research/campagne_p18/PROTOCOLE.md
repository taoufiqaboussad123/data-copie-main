# P18 — différences de remise entre véhicules appariés

**Préenregistré le 14 décembre 2026, avant tout entraînement P18.** P17 est clos : P12 reste la référence et `service_history` reste dans les auxiliaires de valorisation.

## Hypothèse et approche

À véhicule comparable, l’écart de remise peut être partiellement prédit par l’écart de prix affiché et de kilométrage, avec quelques écarts d’annonce observables. P16 a relevé, parmi les paires négociables à km proches et prix séparés de plus de 22 %, une remise moyenne supérieure de 5,98 points pour l’annonce plus chère, contre 4,47 points prévues par P12. Ce constat est descriptif et ne garantit pas une baisse de MAE.

Le premier modèle sera une Ridge linéaire, sans intercept, sur différences antisymétriques. Une paire est admissible si les deux annonces sont négociables, ont des valeurs renseignées et identiques pour marque, modèle, année, cylindrée normalisée, carburant et boîte, proviennent de vendeurs différents, ont un kilométrage connu à moins de 30 000 km d’écart et un prix normalisé différent. Les paires sont construites exclusivement dans l’apprentissage du pli courant. Aucun seuil ni réglage ne sera choisi avec les cibles des plis évalués.

Les variables de paire sont les différences signées de log-prix, de kilométrage (par 100 000 km), de type professionnel, et des indicatrices « entretien oui/non », plus les interactions impaires `Δlog(prix) × |Δkm|` et `Δkm × |Δlog(prix)|`. L’année et les caractéristiques techniques principales sont contrôlées par appariement exact. La mise à l’échelle est ajustée sur les seules paires d’apprentissage, sans centrage; Ridge utilise alpha=10, sans intercept. Ces choix sont fixes.

## Anti-fuite et pondération

- Les plis externes sont ceux de P12/P9/P10, graine 947123. Pour chaque pli, la validation est masquée avant que ne soient formées les paires d’entraînement. Les étiquettes du pli externe ne sont jamais accessibles à la construction ou à l’ajustement des paires.
- Le modèle P18 ne réutilise aucun résidu supervisé ni cible auxiliaire P12. Aucune décision n’est optimisée sur les prédictions évaluées. Le mélange P12/P18 sera fixé à 50/50 avant calcul.
- Chaque annonce admissible peut apparaître dans plusieurs paires. Le poids d’une paire (i,j) sera proportionnel à `1/degré(i) + 1/degré(j)`, puis normalisé à moyenne 1, afin que les annonces à forte densité de paires ne dominent pas l’ajustement.
- Les prédictions de remise d’une annonce q seront ancrées au niveau observé de ses comparables d’apprentissage : moyenne pondérée de `discount_j + f(x_q − x_j)`, avec poids triangulaire `max(0, 1 − |km_q − km_j|/30 000)`. Comme `f(−d)=−f(d)`, l’ordre des deux véhicules ne change pas le signe de l’écart prédit.
- Une annonce négociable n’a un P18 exploitable que si elle a au moins **3** comparables distincts de vendeurs. Sinon, retour exact à P12. Les prix fermes conservent la prédiction P12 (zéro).

## Comparaisons et décision

Comparer P12, P18 seul avec repli P12 si couverture insuffisante, et P12/P18 à poids fixe 50/50 sur les comparables fiables avec repli P12 ailleurs. Rapporter couverture des négociables (au moins 1 puis au moins 3 comparables), nombre de paires et d’annonces distinctes, MAE globale, MAE par pli et segments prédéfinis, ainsi qu’un IC percentile à 95 % de l’amélioration appariée (`perte P12 − perte candidat`) par bootstrap vendeur (5 000 tirages, graine 18018). Vérifier numériquement la symétrie sur les paires et donner les coefficients interprétables.

Un candidat mérite une validation supplémentaire seulement s’il améliore P12 d’au moins **0,03 point**, gagne sur au moins **4/5 plis**, a une borne inférieure de l’IC vendeur supérieure à zéro, et ne repose pas sur une couverture négligeable. Le P18 seul et le mélange sont jugés séparément. Si aucun ne satisfait ces conditions, la campagne s’arrête avec P12 conservé.

## Données et limites

Seul `data/train.csv` est autorisé. Les partitions réservées 8173 et 9029, les données de test, sources externes, identifiants d’accès, enrichissements et modèles préentraînés ne seront pas consultés. S7 et les soumissions archivées restent intactes. Aucun réglage Kaggle, aucune soumission, aucun git add/commit/push. L’écart apparié décrit une association prédictive, pas un effet causal du prix.
