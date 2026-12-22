# P118 — Rang CDF brut ajouté à l'expert ordinal historique P99
20 décembre 2026.

- Pilotes historiques 84471613/14, pli 1 chacun, 2000 lignes, 1799 annonces distinctes.
- Exacte parité de l'expert sélectionné hedcal::resid_proxy_relative_1.0 et de la route P99, max 7.11e-15.
- Même architecture et poids d'origine. Une caractéristique monotone ajoutée: logit de F_raw P110 au seuil de remise proposé. P110 interne réellement crossfit par vendeur; test externe préservé. Les caches historiques C/M/N/G/E et les anchors P98 héritent cependant de dépendances non entièrement imbriquées; ce n'est pas une validation indépendante.
- Pour transfert P104T on maintient tous les autres experts et règles congelés et propage le delta à travers les poids convexes P99–P100–P102+–P103T–P104. Ce n'est pas un réentraînement de P104. Le masque old_dealer_known a été vérifié sur les sources P102 et corrigé pour exclure les prix fermes; aucun effet numérique sur les résultats de ces deux pilotes.

| Comparaison | Contrôle | Nouveau | Gain |
|---|---:|---:|---:|
| Expert ordinal | 2.728267 | 2.715815 | +.012452 |
| P99 | 2.648747 | 2.645623 | +.003124 |
| P104T intervention congelée | 2.600324 | 2.598688 | +.001636 |

IC conditionnel vendeur du dernier gain [-.001885,.005998]. Un seed perd. Critère .03 + deux seeds positives + IC positif non franchi. Aucune promotion, aucun candidat test. La reconstruction P83 originale demeure non résolue.
