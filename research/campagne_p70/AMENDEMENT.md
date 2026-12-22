# Correction du pilote P70

Le premier pilote (run1) a utilisé une copule commune, alors que B2 dans
PROPOSITIONS.md prévoit deux copules selon la présence du kilométrage,
rétrécies vers une copule commune. Les résultats run1 sont conservés.
Après lecture du résultat de run1, run2 corrige cette différence sans
modifier les marges, les plis, les contrôles ni le seuil d’arrêt.

Le poids de pénalisation KL de 25, déjà fixé pour la copule commune vers
l’indépendance, est aussi utilisé pour chaque groupe vers la copule commune.
Les groupes sont définis exclusivement par la présence du km. Il s’agit
d’une correction du protocole, pas d’une sélection de paramètres par score.
Le pilote corrigé reste exploratoire sur le même pli.
