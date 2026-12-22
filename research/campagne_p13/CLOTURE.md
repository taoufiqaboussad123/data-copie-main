# Clôture P13 et P13-bis

P13 a testé une valeur latente co-apprise avec le mécanisme de négociation (A : valeur Ridge fixée; B : valeur latente ajustée). Le premier run s'est arrêté parce que B a atteint le plafond de 150 itérations. P13-bis a repris le même premier pli, avec B initialisé depuis A, et augmenté uniquement `maxiter` à 600. B a convergé à l'itération 438; le diagnostic détaillé et les prédictions sont archivés dans [`run_20261214_184449_bis`](run_20261214_184449_bis/BILAN_BIS.md).

Sur le pli 1, la MAE est 3,93330 pour A et 3,71889 pour B, contre 3,24467 pour le témoin P12. La variante conjointe améliore A, mais reste 0,47422 point derrière P12. Ce résultat ne justifie pas de lancer les quatre autres plis, ce qui est conforme à la décision de l'équipe.

## Enseignements conservés

- L'échec initial était une limite d'itérations, pas une preuve de mauvaise prédiction ni une divergence du gradient. `maxiter=600` suffit pour obtenir une convergence numérique sur le pli vérifié; l'architecture et l'objectif n'ont pas eu besoin d'être changés.
- Le gradient analytique a été confirmé par différences finies. Le conditionnement de la Hessienne est élevé malgré le conditionnement modéré des variables. Les paramètres de valeur et de négociation peuvent se compenser, donc la « valeur intrinsèque » n'est pas causalement identifiable avec ces seules observations.
- La convergence de l'optimiseur ne garantit pas la généralisation. Les erreurs sur le premier pli suffisent à écarter toute prétention de gain prédictif P13; aucune conclusion inter-plis n'est tirée.
- Les plis 2–5 et les partitions réservées 8173/9029 restent non consultés pour cette piste. S7 et la référence P12 restent inchangés. Aucun test Kaggle, aucune soumission, aucun commit ni push n'a été effectué.

Les fichiers de l'échec initial restent sous `run_20261214_183343`; P13-bis, ses historiques complets, ses diagnostics et ses métriques restent sous `run_20261214_184449_bis`. Aucun résultat antérieur n'a été écrasé.
