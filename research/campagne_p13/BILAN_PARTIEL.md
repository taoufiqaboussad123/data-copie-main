# P13 Luna High — arrêt au pli 1

## Statut

P13 n'a pas produit de comparaison prédictive complète. Le premier pli a servi au contrôle technique demandé par le plan; la variante B n'a pas convergé dans la limite fixée. Conformément à `PLAN_LUNA_HIGH.md`, l'exécution s'est arrêtée sans modifier les hyperparamètres ni examiner le gain externe pour retoucher la méthode.

## Ce qui a été vérifié

- Les cinq plis KFold de graine `947123` ont été reconstruits et les index/numéros de pli correspondent aux archives OOF P9 et P10.
- La référence arithmétique P12 50/50 se reproduit à **3,15903248** (la valeur `3,15903430` du plan est arrondie/issue du bilan précédent; l'écart est d'environ 0,00000182).
- La reconstruction Ridge du premier pli a utilisé les paramètres prescrits : `decote.ridge(affiche=False, grp=False, n=5)`, graine `947260`.
- Les variables et le prétraitement A/B ont été construits comme prévu à l'intérieur du pli. Les transformations ne contiennent ni `id`, ni `seller_id`, ni `n_messages`, ni prix direct dans X/Z; `seller_type` ne sert qu'à choisir les deux intercepts et pentes.
- Le contrôle du gradient analytique par différences finies sur les lignes internes a réussi.
- L'optimiseur A a convergé. L'optimiseur B s'est arrêté après 150 itérations avec `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`.

## Ce que l'arrêt signifie

Ce message ne démontre ni que B serait moins précis ni que la valeur conjointe serait inutile : il indique seulement que l'optimiseur n'a pas satisfait un critère de convergence dans le budget de 150 itérations. Par la règle d'arrêt du protocole, aucun score de validation n'a été calculé pour A ou B, aucun pli 2–5 n'a été ajusté et aucun bilan par segment ou bootstrap n'est disponible. Les estimations optimisées du pli 1 n'ont pas été archivées par le processus interrompu; l'état de convergence est conservé dans `run_20261214_183343/run_status.json`.

Il est donc impossible de conclure à une amélioration globale, par pli ou sur les segments difficiles. Le seuil de progrès P13 n'a pas été testé et aucun passage à P14/P15 n'est justifié.

## Conservation et règles

- S7 reste en réserve avec sa MAE locale de **3,15903**. Son SHA-256 actuel est `0573ecdc723b90fa8bb49b563c176bbe9eaefac81a1d5338e562adbc36590cc4`; le script P13 n'écrit pas dans `submissions/`.
- Les archives P9, P10 et l'audit P12 ont conservé leurs empreintes.
- Les partitions réservées `8173` et `9029` et `test.csv` n'ont pas été consultés.
- Aucune soumission, aucun commit ni push n'a été effectué.

Les index CV conservés sont dans [`run_20261214_183343/indices.npz`](run_20261214_183343/indices.npz). Le script reproductible est [`run_luna_high.py`](run_luna_high.py). Toute poursuite nécessite d'abord une nouvelle recette d'optimisation autorisée, car le plan actuel impose l'arrêt plutôt que l'augmentation de `maxiter`.
