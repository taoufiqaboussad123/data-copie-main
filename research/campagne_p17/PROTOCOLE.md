# P17 — séparation du rôle économique de l’historique d’entretien

**Préenregistrement — 14 décembre 2026, avant tout nouvel ajustement.**

## Hypothèse

`service_history` peut aider directement à prédire une remise, mais son usage dans les auxiliaires de valorisation du prix net peut absorber une part de cette association ou introduire un décalage de rôle. Nous testons donc son retrait de ces deux seuls auxiliaires, sans préjuger d’un effet causal.

## Comparaison et changement autorisé

- Référence figée : prédictions P12 = moyenne 50/50 des OOF S5 lambda 1 (P9) et S6 factorisation rang 2 (P10), MAE publiée 3,1590343.
- Variante S5 : Ridge de valorisation de P9, cible lambda 1 et tous paramètres inchangés; son seul changement est l’exclusion du terme `service_history` de la matrice auxiliaire.
- Variante S6 : pipeline P10 rang 2, architecture, facteurs, réglages et plis inchangés; son seul changement est la même exclusion dans la matrice Ridge auxiliaire qui alimente les résidus de factorisation.
- `service_history` et les variables du modèle final de remise restent inchangés dans les deux branches.
- Le témoin S5 et S6 P12 est aussi recalculé uniquement pour vérifier la parité, et non pour le remplacer. Les deux variantes et leur mélange 50/50 sont comparés à la référence figée.

## Validation et prévention des fuites

- Données officielles `data/train.csv` uniquement. Plis `947123`, cinq plis de développement déjà utilisés en P9/P10/P12; l’ordre et les indices OOF archivés doivent correspondre exactement.
- Tous les estimateurs auxiliaires, encodages et facteurs sont réajustés dans chaque partition externe. Les valeurs auxiliaires d’apprentissage sont strictement OOF avec les plis internes déjà définis par S5/S6, y compris dans les trois plis internes servant au correcteur résiduel.
- Aucune cible du pli externe ne sera disponible à la fonction d’ajustement. Les étiquettes sont rétablies après chaque pli.
- Les partitions réservées 8173 et 9029 ne sont ni lues ni utilisées. Pas de test, leaderboard, sources externes, modèles préentraînés ou messages.
- Aucune recherche d’hyperparamètre, aucun autre changement de fonction, aucune soumission.

## Mesures et décisions préétablies

Rapporter MAE OOF globale, cinq MAE par pli, gains appariés (référence moins candidat), et bootstrap percentile à 95 % des gains, rééchantillonné par `seller_id` (5 000 tirages, graine 17017). Rapporter les mêmes MAE/gains par `service_history` (absent/oui/non), vendeur (dealer/private), prix ferme/négociable, km présent/absent, anciens (année ≤ 2011) et leurs intersections principales disponibles. Les groupes très petits seront signalés sans interprétation forte.

La piste sera considérée suffisamment prometteuse pour demander une décision sur une confirmation indépendante seulement si le mélange 50/50 améliore la référence d’au moins **0,03 point**, gagne sur au moins **4 des 5 plis**, et l’IC apparié par vendeur n’inclut pas zéro. Un signal plus petit ou limité à un segment sera rapporté comme exploratoire, sans élargir la campagne automatiquement. Le signe attendu secondaire, défini avant entraînement, est une réduction de l’écart médian de résidus de remise entre historique déclaré « non » et « oui »; ce n’est pas un critère de succès seul.

## Conservation et limites

Les sorties P17 seront nouvelles et propres à `research/campagne_p17/`; aucune référence, soumission, expérimentation historique ou partition réservée ne sera écrasée. Les conclusions seront prédictives : une amélioration ne prouverait pas que l’entretien cause une remise.
