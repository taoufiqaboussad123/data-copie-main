# P119 — Calibration P116 avec graphe inductif de marché
20 décembre 2026.
P110 brut interne/out-of-fold et externe, même protocole GroupKFold P106 (plis 1,3, 2205 observations), hyperparamètres, seuils, poids, pool 50/50 P106/P116. Graphe calculé sur covariables de la référence externe uniquement; exclut même vendeur et self, pas de cible dans les features du graphe. Registre des sous-plis P110 et absence de vendeur commun vérifiés. Aucun fit sur les labels externes.

| Comparaison | Contrôle | Nouveau | Gain |
|---|---:|---:|---:|
| Standalone | 3.070329 | 3.047465 | +.022864 |
| Pool P106/graph | 3.029881 | 3.053336 | -.023455 |
| Pool P106/graph/P116 (50/25/25) | 3.029881 | 3.038246 | -.008365 |

Le standalone gagne sur les deux plis mais l'IC vendeur [-.042055,.100323] contient 0, et gain <.03; les deux mélanges perdent sur les deux plis. Pas d'extension. Ces MAE sont propres aux deux plis groupés et non comparables au P104 historique.
