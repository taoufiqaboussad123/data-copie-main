# P115 — Optimisation ciblée du risque réellement déployé
20 décembre 2026. Deux pilotes historiques, aucune soumission.
P114 a reconstruit le champion à branches gelées, l'ajout distributionnel est rejeté. P115 vise la différence d'objectif: experts originaux ajustés globalement puis mélangés à 30% sur régimes distincts. Nouvelle fonction de risque L1 lissée de la combinaison (70% proxy P102+ de référence, 30% expert), poids 1 dans régime cible, .25 ailleurs pour partial pooling; pénalité dans l'échelle du déplacement final (.30²). Le contrôle focus_point optimise prédiction d'expert seule avec poids de régime identiques. Le proxy P102+ de référence est approximatif et ses features héritées ne sont pas parfaitement imbriquées; P115 n'est pas une reproduction de la totalité de l'apprentissage historique, et son objectif est celui de P103T avant le dernier étage P104. La règle P104, les coefficients et masks de déploiement restent inchangés. Pas de CDF P110 dans P115.
| Modèle | MAE | Gain P104T | IC conditionnel |
|---|---:|---:|---:|
| P104T | 2.6003244594 | 0 | |
| focus_point | 2.5985984123 | .0017260471 | [-.006544,.007004] |
| route_risk | 2.6660019946 | -.0656775351 | [-.105932,-.037170] |
| route_risk_dealer | 2.6208358556 | -.0205113961 | [-.050303,-.003742] |
| route_risk_private | 2.6454905984 | -.0451661390 | [-.071531,-.019772] |
8/8 fits convergents. Le risque du mélange améliore l'objectif d'apprentissage mais induit des déplacements moyens importants de l'expert (2.92–3.06 chez branche dealer, ca. 1.87–2.20 privé), amplifiant le décalage référence/query. Les deux seeds perdent. Focus_point ne gagne qu'une seed; son petit gain n'est pas robuste. Pas de promotion, ni recalcul des huit autres plis. Aucun ajustement aux labels test ni au classement.
P104T demeure champion connu (MAE historique entière 2.6280239488; public déclaré 2.67968); ces pilotes ne sont pas le score total. 
