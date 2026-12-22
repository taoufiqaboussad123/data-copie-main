# P100 — Anomalies conditionnelles, champ spatial modulé et spécialistes des annonces difficiles

## Résultats effectivement exécutés

75 variantes de prédiction dans neuf familles (incluant ablation et budgets d'optimisation), évaluées sur les dix plis historiques. La sélection est exploratoire sur les mêmes 5 000 annonces répétées sous deux partitions. Aucun entraînement ni sélection sur les cibles test, aucune soumission Kaggle.

| Modèle | Seed 84471613 | Seed 84471614 | MAE moyenne |
|---|---:|---:|---:|
| T4 | 2.944805 | 2.954446 | 2.949625 |
| P96 | 2.720162 | 2.749777 | 2.734970 |
| P97 | 2.710195 | 2.740813 | 2.725504 |
| P98 | 2.692204 | 2.728431 | 2.710318 |
| P99 | 2.658083 | 2.696128 | 2.677106 |
| **P100 retenu** | **2.644042** | **2.682637** | **2.663340** |
| P100 agressif (non recommandé) | 2.643059 | 2.678920 | 2.660990 |

Gain retenu vs P99 : 0.01376598 (0.514 %), 10/10 plis gagnés, gain par seed 0.01404064 et 0.01349131. Bootstrap apparié par vendeur, 5 000 tirages, après moyenne du gain par annonce entre les deux seeds : intervalle conditionnel 95 % [0.005547 ; 0.022448]. Les plis gagnent entre 0.001270 et 0.026221. Gain OOF vs P96 : 0.071630 (2.62 %). Gain OOF vs T4 : 0.286286 (9.71 %). Le candidat agressif gagne 0.016116 sur P99 mais seulement 8/10 plis, IC95 [0.002874 ; 0.029623]. Il n'est pas recommandé. Aucun résultat ici ne prouve un saut de 0.10 MAE. Ne pas confondre les OOF avec les scores publics : la dernière capture P96 était 2.72441 (7e), et le leader 2.32290. Les scores publics de P97–P100 sont inconnus.

## Ce qui explique encore la perte

| Segment observable | n | MAE P99 | Part de la perte totale P99 |
|---|---:|---:|---:|
| Kilométrage manquant | 816 | 5.081755 | 30.98 % |
| Âge >= 12 ans (2019 moins reg_year) | 797 | 4.702746 | 28.00 % |
| Union âge >= 12 OU km manquant | 1287 | 4.698988 | 45.18 % |
| Privés négociables | 2359 | 2.907363 | 51.24 % |

Les segments se recouvrent. L'union ci-dessus concentre 45.18 % de l'erreur sur 25.74 % des lignes. Pour gagner 0.10 MAE globalement uniquement sur ces annonces, il faudrait réduire leur MAE d'environ 0.389, et non de quelques millièmes. Les observations dont la vraie remise dépasse 0.3 contribuent à 82.75 % de la MAE P99 ; cette information cible est uniquement descriptive (indisponible au test).

La corrélation descriptive des résidus P99 (seed 84471613) entre privés négociables avec km et leurs 1, 5 et 15 plus proches voisins géographiques de même ville/régime vaut respectivement -0.012, -0.027, -0.054. La proximité géographique brute n'est donc pas une raison suffisante pour relancer k-NN/KDE global.

## Expériences

1. **Spatial / GP** : approximation de processus gaussien multiscalaire par bases RBF blanchies, blocs propres à chaque ville, interactions seller type/prix ferme/km absent, Tobit positif censuré à 0.35, hétéroscédasticité, pondération des privés négociables et prix hédonique. Huit variantes, aucun gain global significatif ; meilleur mélange global 10 % à MAE 2.677119 (vs 2.677106 P99). Les 80 optimisations atteignent leur budget de 250 itérations ; ce n'est pas une preuve d'absence de tout potentiel GP.

2. **Inverse** : factorisation de loi jointe. Prior des remises calculé sans asking price, sans features supervisées C/M/N/G ni features dérivées du prix ; probabilité du prix résiduel conditionnel à chaque remise candidate, modèle Student t de localisation/échelle, vraisemblance appliquée aux masses du prior. Prix résiduel issu des prix hédoniques OOF de P99 et non du prix net. Les variantes globales perdent. Chez les prix fermes, asinh_stable_1.0 à 30 % donne un gain global de 0.002350, mais 6/10 plis seulement. Retenu uniquement dans variante agressive.

3. **Pressure** : résidualisation multivariée de 17 attributs observés (prix, odomètre, photos, description, titre, nombre d'annonces, ancienneté vendeur, premier propriétaire, téléphone vérifié, historique d'entretien, prix ferme, options et certains manquants) par rapport au contexte observable du véhicule, de la localisation, de la temporalité. Ridge hiérarchique et HGB ; estimations de variation conditionnelle, anomalies standardisées, interactions. Pas de cible discount à l'étape de construction. Crossfit en 4 blocs GroupKFold par vendeur sur la référence ; query externe prédite à partir de la référence complète. Correction LAD lissée, correction ordinale et modèles de queue/Tobit. L'expert compact_lad_relative est utile.

4. **Ablation** : à poids 20 % global, compact_lad_relative avec anomalies gagne 0.002587 sur P99, sans anomalies 0.000395. Chez privés négociables km connu, au même poids, gain global 0.003297 avec anomalies vs 0.002352 sans. Chez professionnels négociables : 0.001017 avec vs 0.000113 sans. Donc la résidualisation apporte de la complémentarité, mais pas un saut majeur.

5. **Modulated** : champ latent d'ellipses rotatives, amplitudes modulées non seulement par vendeur/prix ferme/km manquant mais aussi par âge, km, prix et interaction âge-privé flexible. Modulation de l'échelle latente par le champ et nouvelles variables hédoniques. Le modèle à quatre ellipses raw est le plus complémentaire. Les 60 ajustements à 350 itérations atteignent la limite.

6. **Fieldgate** : arbre et ridge de risque conditionnel entre champ P99 et champ modulé P100. Quatre sous-plis GroupKFold par vendeur au sein de chaque référence externe. Apprentissage du gain relatif de MAE dans les privés négociables km connu. Remplacement d'une partie de la composante spatiale P99 existante. Ridge_1.0 : gain 0.004981, 9/10 plis ; tree_1.0 : gain 0.004894, 9/10 ; poids fixe 0.75 de la composante spatiale : gain 0.005773, 8/10. L'arbre appris ne domine pas un mélange simple ; non retenu. Les features historiques ne sont pas intégralement imbriquées pour ce second niveau ; les labels externes ne sont pas fournis pendant l'ajustement.

7. **Converge / Converge2500** : même variante field_four (mêmes deux initialisations, même objectif pénalisé), extension de la limite de 350 à 1000 puis 2500 itérations. À 2500, neuf ajustements sur dix atteignent encore le plafond : un seul satisfait le critère numérique de convergence (seed 84471613 pli 5, 2059 itérations). Toutefois les prédictions sont utilisables et le résultat OOF s'améliore. L'optimisation prolongée n'est pas une preuve d'exactitude du champ ni de convergence à un optimum global. Le nouveau champ à 2500, mélangé uniquement aux privés négociables km connu, apporte le gain principal.

8. **Hard** : expert partiellement poolé pour l'union âge >= 12 ou km absent. Modèles de résidus LAD et quantiles, pondérations des exemples hors segment 0, 0.2, 0.5, plus correction ordinale dédiée. Aucune branche ne transforme le segment difficile dans son ensemble ; l'expert rich_lad_0.0_tail est complémentaire sur les 410 privés flexibles sans km uniquement.

## Règle sélectionnée

Les poids de chaque ligne sont des mélanges de prédictions et pas nécessairement un mélange exact de distributions. Soit p = P99 ; a = correction relative LAD avec anomalies ; s = champ modulé à quatre ellipses, budget 2500 ; h = expert résiduel de queue pour annonces difficiles.

| Régime | Formule |
|---|---|
| Prix ferme | p |
| Professionnel négociable | 0.80 p + 0.20 a |
| Particulier négociable km connu | 0.45 p + 0.30 a + 0.25 s |
| Particulier négociable km absent | 0.85 p + 0.15 h |

La variante agressive modifie les prix fermes avec 0.70 p + 0.30 inverse::asinh_stable_1.0 et conserve les autres règles. La règle retenue privilégie les plis gagnés plutôt que le score exploratoire minimal. Les poids ne sont pas ajustés sur le classement Kaggle.

| Segment | n unique | MAE P99 | MAE P100 | Gain |
|---|---:|---:|---:|---:|
| Prix ferme | 1206 | 1.880899 | 1.880899 | 0 |
| Professionnels négociables | 1435 | 2.967731 | 2.964186 | 0.003545 |
| Particuliers négociables km connu | 1949 | 2.437837 | 2.408423 | 0.029414 |
| Particuliers négociables km absent | 410 | 5.139332 | 5.123683 | 0.015649 |
| Union âge >= 12 OU km manquant | 1287 | 4.698988 | 4.692257 | 0.006731 |

Voir P100_RESULTS.csv, P100_fold_results.csv, P100_segments.csv et l'intégralité des mélanges simples dans p100_work/route_search.csv.

## Candidat test et limites

Le CSV retenu compte 3 000 lignes ; 2 214 prédictions modifiées par rapport à P99 ; déplacement absolu moyen 0.166278 ; min 0 ; max 31.440398. Format id,discount ; identifiants/ordre de sample_submission vérifiés, valeurs finies dans [0,100]. SHA256 4b1adf0ae837631bff85e1bc7772b8df36e6be696ba88d32c570d7dd4e8573d0. Le fichier agressif est inclus pour audit, pas recommandé. Les experts test sont entraînés sur 5 000 références, contre 4 000 en CV.

Les 10 plis réutilisent les mêmes 5 000 annonces, et les plis historiques ne sont pas complètement seller-disjoint. Les features de P95–P99 et le proxy P97 héritent de dépendances internes entre blocs ; le second niveau de calibrage n'est pas intégralement nested. Les colonnes identifiantes ne sont pas des prédicteurs, seller_id sert aux exclusions/groupes et bootstrap ; n_messages exclu. Aucune donnée extérieure. Les choix et poids sont sélectionnés sur les mêmes OOF ; le bootstrap ne corrige pas cette sélection et ne remplace pas une confirmation indépendante. Le modèle spatial n'a pas atteint le critère de convergence à 2500 sur neuf plis et sur le test complet. Sans cibles test, impossible de garantir un gain public ou privé, ni le rang.

## Prochaine vraie campagne de rupture : P101

Ne pas multiplier les mélanges de P100. Les 1 287 annonces âgées ou sans km restent le gisement observé (45.18 % de la perte P99). Le nouveau spécialiste direct ne gagne que 0.0067 MAE sur cette union, donc la simple segmentation est insuffisante. Pour viser 0.10–0.20 de baisse globale, attaquer la cause de l'incertitude de la remise :

- Modèle latent de condition du véhicule (âge, véritable kilométrage, équipement, valeur de marché, historique de service). Estimer conjointement la loi des covariables observées et de la remise avec mécanisme de kilométrage manquant informatif; ne pas imputer une moyenne. Tester si les attributs de présentation apportent une information indépendante du prix sur cette condition.
- Simuler un masquage artificiel du km sur références observées, sous plusieurs mécanismes de non-réponse compatibles avec train; comparer les distributions reconstruites et diagnostiquer si l'incertitude conditionnelle est réductible. Ne pas prétendre identifier le kilométrage véritable des absents sans hypothèse.
- Fixer avant l'essai une partition de confirmation seller-disjoint nouvelle et réserver les labels de cette partition aux seuls scores finaux. Il faut reconstruire les bases anciennes pour comparer proprement P100 et P101 sur cette partition ; les OOF historiques ne sont pas une nouvelle confirmation.
- Pour un saut global de 0.10 à partir de l'union difficile, exiger au minimum 0.389 d'amélioration locale sur le nouveau protocole, avec un effet de signe stable sur les autres régimes. Si aucun nouveau signal ne ressort du diagnostic, conserver P100 au lieu de promettre un résultat imaginaire.

Aucune soumission Kaggle effectuée.

## Contrôle de reproductibilité

Sur le premier pli de la seed 84471613, les trois experts sélectionnés réentraînés à partir des features archivées ont des écarts absolus maximaux inférieurs à 1e-8 (de l'ordre de 1e-15). Les règles OOF des deux seeds sont reproduites à 7.11e-15 et le routage test à 3.55e-15. Voir p100_work/parity.log. Ce contrôle ne concerne qu'un pli réentraîné sur features gelées ; il ne reconstruit ni les features complètes ni les dix références historiques.
