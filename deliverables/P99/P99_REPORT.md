# P99 — Champ spatial latent, décision sous MAE et prix de marché hiérarchique

## Résultat

Le candidat P99 est **exécuté sur les dix plis historiques**. Il atteint **2.67710564 MAE**, gain de 0.03321207 face à P98 (1.225%), 10/10 plis gagnés, gain de 0.05786403 face à P96 (2.12%) et de 0.27251983 face à T4. Il s'agit d'une progression substantielle de validation, pas d'une preuve d'un saut de 0.1 point.

| Modèle | Seed 84471613 | Seed 84471614 | MAE moyenne |
|---|---:|---:|---:|
| T4 | 2.944805 | 2.954446 | 2.949625 |
| P96 | 2.720162 | 2.749777 | 2.734970 |
| P97 | 2.710195 | 2.740813 | 2.725504 |
| P98 | 2.692204 | 2.728431 | 2.710318 |
| **P99** | **2.658083** | **2.696128** | **2.677106** |

Gains sur les deux seeds : 0.034121 et 0.032303. Bootstrap vendeur apparié, 5 000 tirages sur les gains moyens des deux seeds : IC95 conditionnel [0.017726 ; 0.049708]. Tous les plis gagnent (minimum 0.013140, maximum 0.057942). Les 5 000 annonces sont les mêmes sur les deux seeds : ils ne constituent pas des observations indépendantes.

## Diagnostic du blocage

La contribution à la MAE P98 des remises strictement supérieures à 0.3 est 2.25118/2.71032 (83.06% de la perte). Les 2 671 remises de ce groupe ont une MAE de 4.21411, contre 1.01158 pour les zéros et 0.90039 pour les atomes à 0.3. La classification parfaite du régime 0 / 0.3 / >0.3, combinée à la meilleure médiane conditionnelle de queue testée (sqrt Student), donne une MAE oracle de 1.82843. **Cet oracle consulte les vraies cibles et n'est jamais utilisé pour prédire**, ni une borne de Bayes prouvée. Il montre le potentiel théorique si le régime était connu, non le gain accessible.

L'AUC OOF du meilleur classifieur de Y<=0.3 est 0.89866 sur l'ensemble ; 0.86010 chez les particuliers négociables, 0.80281 chez les professionnels négociables et 0.81236 chez les particuliers négociables sans km. Malgré cette discrimination, les erreurs près de la médiane et les erreurs d'amplitude limitent le gain de MAE.

La géographie est très utile, notamment à Casablanca et Tanger : parmi les particuliers négociables, la fréquence du régime >0.3 est plus faible dans le quartile interne de distance de Mahalanobis empirique que dans le quartile externe (Casablanca 49% vs 86%, Tanger 41% vs 88%, diagnostic descriptif calculé sur train complet). Les autres villes ont des profils différents. Aucun centre ou zone n'est revendiqué comme authentique mécanisme causal.

## Expériences exécutées

Neuf familles et 300 variantes de prédictions sur chacun des dix plis (incluant les mélanges de têtes, les différents niveaux de régularisation et les choix de décision). Les résultats exploratoires de chaque famille sont dans P99_family_results.csv et l'intégralité des variantes et pondérations simples dans p99_work/route_search.csv. Les deux seeds partagent les observations. Les expériences négatives sont préservées.

1. **Structural** : tête de probabilités 0 et <=0.3, puis loi de queue conditionnelle de Student transformée (raw, sqrt, asinh, log) ou quantiles HGB. La géographie est modélisée via polynômes, RBF, harmoniques et interactions. Aucun gain global substantiel.
2. **Hotspot** : classification de seuil avec centres/rayons elliptiques appris sur référence, composante spécifique particuliers flexibles. Échec global (meilleur mélange à 10% 2.76523).
3. **Tobit** : masse basse issue d'une distribution latente censurée à 0.35, séparation du zéro structurel, quatre transformations et distribution empirique des résidus censurés. Gain limité chez privés flexibles avec km.
4. **Risk** : critic qui prédit E[(|Y-a|-|Y-p|)/|a-p| | X,p,a], pour actions au-dessus/en-dessous de l'ancre et aux atomes. Recherche de l'action à coût minimal avec pénalisation du déplacement. Contraintes monotones sur la pente de la sécante (convexité de la perte). Ancre de référence issue du proxy P97 v2, requête ancrée en P98. Bon complément sur professionnels négociables et privés flexibles sans km.
5. **Selection** : mécanisme latent gaussien bivarié de sélection (type Heckman généralisé), où le bruit de la sélection zéro et celui de la sévérité peuvent être corrélés. Censure explicite et intégration numérique, probabilité de la porte crossfit par vendeur. Gain modeste.
6. **Hedonic + Hedcal** : estimation de log-prix demandé et net via ridge à noyaux hiérarchiques, mélange d'identité make/modèle, proximité char n-gram de version, interactions modèle × dépréciation, similarité technique et kilométrage. 55 blocs indépendants (50 validation + 5 test) construits sur référence uniquement. Erreur de prix P96 HGB 0.184335 ; consensus nouveau 0.172529 ; meilleur noyau exploratoire (alpha 0.4 K1) 0.167054. Ce sont des MAE de log-prix, PAS du discount. Calibration résiduelle ordinale enrichie avec les écarts de prix et leur dispersion, apporte un gain global.
7. **Generative** : estimateur de densité des profils continus et binaires conditionnel aux régimes de remise, EM Gaussian + Bernoulli, mélange de densités conditionnelles sur groupe prix ferme/vendeur et marginale. Densités d'apprentissage crossfit par vendeur au sein de la référence, calibrateur logistique. Expert gmm_0.5_sqrt apporte un gain modeste sur prix fermes.
8. **Geotobit** : modélisation du champ spatial de sévérité par 1 ou 2 ellipses, via vraisemblance Tobit censurée et zéro séparé. Gain substantiel vs autres variantes sur les privés négociables à km connu.
9. **Geofield** : extension principale, **trois ellipses rotatives apprises par ville** avec amplitude dépendante du groupe vendeur, prix ferme et absence de km, et régression de localisation/échelle hétéroscédastique. Les paramètres de forme, position, orientation et amplitude sont estimés simultanément sur la vraisemblance censurée positive, avec régularisation. Deux initialisations et sélection de l'objectif pénalisé référence. Variante raw_3_0.02 : gain global 0.017214 si mélangée à 40% de P98 uniquement chez particuliers négociables km connu (10/10). Application globale de cette même variante au poids 25% : gain 0.010594, 7/10. Les résultats démontrent la valeur du routage. Les itérations sont bornées et il n'y a pas de contrôle systématique de convergence de chaque optimisation ; la forme à trois ellipses est une approximation prédictive et non une preuve de trois zones réelles.

## Règle finale retenue

p = P98, h = correction résiduelle ordinale avec prix hiérarchique, s = champ latent ellipsoïdal censuré, r = critic de risque, g = expert de densité générative. Les poids sont des mélanges de prédictions médianes, pas un mélange exact des lois de probabilité.

| Régime | Formule |
|---|---|
| Prix ferme | 0.40 p + 0.35 h + 0.25 g |
| Professionnel négociable | 0.15 p + 0.35 h + 0.50 r (full_tail_small_proxy_0.06) |
| Particulier négociable, km connu | 0.25 p + 0.35 h + 0.40 s |
| Particulier négociable, km absent | 0.75 p + 0.25 r (compact_rel_large_proxy_0.15) |

P99 ne réintroduit pas de nouveau snap à 0.3. Le routage est fixe, choisi exploratoirement après inspection des validations. La variante plus agressive sur les prix fermes donne un gain moyen légèrement supérieur, mais un gain minimal par pli plus faible ; choix de la version plus stable.

| Segment | n unique | P98 | P99 | Gain |
|---|---:|---:|---:|---:|
| Prix fermes | 1206 | 1.886612 | 1.880899 | 0.005713 |
| Professionnels négociables | 1435 | 2.985054 | 2.967731 | 0.017322 |
| Particuliers négociables km connu | 1949 | 2.502741 | 2.437837 | 0.064904 |
| Particuliers négociables km absent | 410 | 5.158392 | 5.139332 | 0.019060 |

## Validation et limites

Les cibles de la requête externe ne sont pas fournies aux modèles P99. Aucun identifiant et aucun n_messages ne sont un prédicteur. seller_id uniquement pour les groupes et exclusions/bootstrap. Les bases C/M/N/G et les proxies P97 héritent de P95–P98 : certaines features de référence internes peuvent dépendre des labels de l'autre bloc interne, et les partitions externes historiques ne sont pas totalement seller-disjoint. La calibration interne n'est donc pas entièrement imbriquée. Les poids et les variantes ont été sélectionnés sur les mêmes OOF et l'IC ne corrige pas cette sélection ; aucune partition de confirmation indépendante. Le score public de P96 communiqué par l'utilisateur est 2.72441, mais les valeurs P98/P99 sont OOF, non scores publics. Il n'est pas légitime de soustraire mécaniquement 0.05786 au score Kaggle de P96, ni de garantir un nouveau classement. Aucun accès ou envoi Kaggle.

## Fichier test

3 000 prédictions, 2 201 modifiées vs P98, déplacement absolu moyen 0.323489, min 0, max 30.985345. Format id,discount, IDs et ordre officiels, valeurs finies dans [0,100]. SHA256 : 0ba66ebda4f72ed01bd27803996d45996e5e6aede245299e7bd72f9d5128f42e. Apprentissage test sur 5 000 références plutôt que 4 000 en validation.

## Prochaine étape

P100 doit viser un changement de régime plutôt qu'une recherche de nouveaux poids. Le résultat le plus informatif de P99 est le champ spatial censuré à amplitudes conditionnelles, dont le gain est répliqué sur les deux seeds. Tester une formulation conjointe à champ spatial partagé de mobilité/prix/pression de négociation (plusieurs échelles et régularisation hiérarchique), avec un protocole indépendant seller-disjoint et estimation de la complémentarité avant l'entraînement. En raison de la réutilisation des validations, ne pas augmenter aveuglément le nombre d'ellipses ni régler sur le leaderboard public.

## Contrôle de reproductibilité

Réentraînement des cinq experts sur le premier pli de la graine 84471613 : écart max 3.55e-15 pour chacun face à ses prédictions expérimentales. Calcul de la règle OOF P99 : maximum 7.11e-15. Rejeu de la règle sur les 3 000 lignes test à partir des experts archivés : maximum 7.11e-15. Le contrôle porte sur un pli réentraîné et sur le routage test, pas sur la reconstruction intégrale des modèles historiques. Voir p99_work/parity.log.
