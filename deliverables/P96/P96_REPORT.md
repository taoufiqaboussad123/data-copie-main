# P96 — Distribution de valeur marchande et hurdle spécialisé

## Résultats exécutés

| Modèle | Seed 84471613 | Seed 84471614 | Moyenne |
|---|---:|---:|---:|
| T4 | 2,944805 | 2,954446 | 2,949625 |
| P94 | 2,775730 | 2,789001 | 2,782366 |
| P95 | 2,736795 | 2,766848 | 2,751822 |
| **P96** | **2,720162** | **2,749777** | **2,734970** |

Gain de 0,016852 MAE contre P95 (0,61 %), 0,214656 contre T4 (7,28 %), dix plis sur dix. IC bootstrap vendeur apparié (5 000 tirages, gains moyennés par annonce entre seeds) [0,008561 ; 0,025809]. Les deux seeds utilisent les mêmes cibles. Cet intervalle conditionnel ne corrige pas la sélection exploratoire de variantes ; aucune confirmation indépendante ni aucun résultat Kaggle.

## Approche

Cinq références économiques sont apprises à chaque découpe sans étiquette de requête : distributions conditionnelles des prix affichés et des prix nets reconstruits à partir de y dans le train de référence uniquement (quantiles 15/50/85 % HGB), modèle textuel Ridge à n-grammes char de make/model/version, distribution du kilométrage estimé (20/50/80 %) et probabilité d'absence du kilométrage. L'écart prix observé/référence et les largeurs d'intervalles caractérisent l'incertitude. Les prix nets reconstruits ne sont pas des transactions observées indépendamment de la cible. Les vingt-et-une colonnes M sont ajoutées au jeu compact de P95. Pas de donnée externe, pas de n_messages, pas d'identifiant comme prédicteur. ID sert à aligner ; seller_id sert aux exclusions et regroupements.

Pour chaque pli externe historique (4000/1000), les quatre partitions internes GroupKFold produisent 4000 lignes de calibration OOF (3000 référence / 1000 requête par partition) ; chaque apprentissage des références et des features est réalisé exclusivement sur les lignes de référence. Les groupes vendeur sont disjoints dans ces partitions INTERNES. Les découpes EXTERNES héritées de P83 ne sont PAS group-disjointes : 100 à 112 vendeurs communs entre train et validation externe selon les plis. Le bootstrap agrège par vendeur, et les exclusions spatiales de P95 restent en place. Les chiffres valident la comparaison dans ce protocole historique, pas une performance sur des vendeurs entièrement nouveaux.

La prédiction externe conserve P95 comme socle :
- kilométrage absent : 75 % P95 + 25 % médiane de la loi lognormale spécialisée, poids 6 sur km manquant, features réduites + M ;
- kilométrage connu et P94 > 0,3 : 75 % P95 + 25 % d'un ensemble (25 % ordinal, 25 % ordinal focalisé, 50 % hurdle : atomes 0 et <=0,3 + CDF conditionnelle sur y > 0,3). Les deux premiers sont ancrés sur la moyenne T4/P94, hurdle sur moyenne T4/P95 ;
- sinon P95 inchangé.

Aucune étiquette de requête n'est utilisée pour calculer la prédiction ; y externe sert au score et à la sélection exploratoire. Le choix de ces poids et seuils a été effectué après comparaison sur les mêmes validations.

## Pistes écartées

- Alignement du surrogate sur T4 (pseudo-ancre, T4 externe appris sur le train de référence) : meilleur gain diagnostique < 0,004 ; non retenu.
- Distribution de référence suivie d'une calibration 800/200 : ne dépasse pas P95 de façon exploitable.
- Champ spatial des résidus cross-fittés : gain maximal négligeable.
- Référence économique + deux ordinaux sans hurdle : 2,738341, 10/10 ; version plus agressive 2,736126, 9/10.
- Hurdle seul dans la correction des km connus : 2,733876, 8/10. Retenu dans une combinaison à poids modéré, 2,734970 et 10/10.

## Segments

Sur les deux partitions, les 816 annonces sans km ont un MAE P95 moyen 5,16739 et P96 5,14097. Pour les annonces avec km et P94 > 0,3, les gains sont 0,02512 et 0,02973 selon la seed. Les autres annonces ne changent pas.

## Candidat local

3 000 lignes, format id,discount, ordre officiel vérifié, toutes les valeurs finies dans [0;100], min 0, max 29,808691. 1 879 prédictions changent par rapport à P95 (tolérance 1e-10) ; déplacement absolu moyen 0,168723. Entraînement final sur 5 000 observations de calibration OOF avec référence 3 750/1 250, puis calcul des caractéristiques de requête avec 5 000 lignes. Ce décalage de taille est une limite de transfert validation/test comme dans P95. SHA-256 du CSV : c0fa25f58abe0379d82d2ebea9f697e2347d4887c23dd9383b8fc68bee1543e4.
Aucune soumission Kaggle.

## Reproductibilité et P96-X

Environnement utilisé : Python 3.12.16, scikit-learn 1.8.0, pandas 2.2.3, numpy 2.3.5, scipy 1.17.0. Les composants du calcul P96 ont été exécutés sur les fichiers officiels. Le runner portable rassemble les composants ; le calcul sélectionné a été rejoué sur le premier pli avec les caractéristiques en cache, écart maximal 3,55e-15 par rapport au résultat OOF archivé. Sur ce pli la parité du calcul P96 est donc vérifiée (distincte de la parité T4 historique). Cependant, sa reproduction de bout en bout depuis zéro n'a pas été chronométrée/exécutée une deuxième fois.

P96-X est une piste séparée, NON exécutée : remplacer le surrogate par les vraies prédictions internes T4. La cause exacte de la non-parité T3 P91 reste à résoudre. LightGBM et les versions historiques sont absents localement. Le script p96_exact_pilot.py exige un environnement original avec le code historique P28/P83 et une parité stricte à 1e-8 sur S11/T3/T4/local_level/neighbors/pit_train avant de calculer le moindre modèle de calibration. S'il échoue, arrêt explicite. Le gain potentiel de cette piste est inconnu. Le script historique est compilé syntaxiquement, mais ses imports et l'exécution de bout en bout ne sont pas validés ici.
