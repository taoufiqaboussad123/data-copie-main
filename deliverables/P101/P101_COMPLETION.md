# P101 — Fin du calcul, 19 décembre 2026

Le checkpoint de la pause était à 65/70. Les cinq plis targetfield manquants sont désormais présents, alignés et évalués. Les sept familles ont 10/10 plis chacune. P101 ne contient pas de nouvelle confirmation indépendante et ne remplace pas P100.

- P100 OOF: 2.663339661979278.
- Meilleur mélange global P101: joint_zone à poids 0.10, MAE 2.661061, gain 0.002279 (8/10).
- joint_gauss à 0.30, uniquement chez dealers à prix négociable: 2.659064, gain 0.004275 (8/10), bootstrap vendeur [-0.004251; 0.012531].
- Ajout de latent4 à 0.20 pour véhicules âgés (>=12 ans) avec km connu: 2.657447, gain 0.005893 (8/10), bootstrap [-0.004192; 0.015991].
- Une correction firm par pit_dealer à 0.50 ajoute du gain moyen, mais 6/10 plis seulement pour la combinaison; non retenue.
- targetfield: pondération des dealers n'améliore pas de façon stable; meilleure variante observée sur ce segment, poids 0.20, gain 0.002236 mais seed2 négative. La pondération des anciens avec km connu n'est pas une percée.
- Audit raw-only seller-disjoint: 3.047113 pour separate gate field, 3.082450 joint gauss et 3.087093 joint zone. Ce n'est PAS une comparaison contre P100 et ne constitue pas une confirmation indépendante des campagnes historiques.

Les diagnostics de masquage et toutes les limites du checkpoint sont conservés. Aucune nouvelle soumission.
