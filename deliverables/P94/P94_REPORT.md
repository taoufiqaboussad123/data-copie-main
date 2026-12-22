# P94 — Minimisation de l'erreur MAE, champs de probabilité et taille de calibration

## Décision

Candidat exploratoire P94 retenu. Le gain sur P93 est modeste, pas le saut de performance espéré.

| Modèle | Seed 84471613 | Seed 84471614 | Moyenne des MAE |
|---|---:|---:|---:|
| T4 | 2,944805 | 2,954446 | 2,949625 |
| P92 | 2,840836 | 2,870054 | 2,855445 |
| P93 | 2,784379 | 2,806343 | 2,795361 |
| **P94** | **2,775730** | **2,789001** | **2,782366** |

Gain P94/P93 : 0,012995, soit 0,465 %. Gain P94/T4 : 0,167260, soit 5,67 %. Huit plis sur dix gagnés (3/5 puis 5/5). Bootstrap groupé vendeur du gain moyen par annonce sur les deux seeds : [0,003753 ; 0,022264]. Seed 1 : [−0,003927 ; 0,020489] ; seed 2 : [0,005880 ; 0,029416]. Les observations sont les mêmes pour les deux seeds. Ces intervalles conditionnent sur des candidats sélectionnés sur les mêmes données et ne sont pas confirmatoires.

La moyenne des prédictions OOF des deux seeds (diagnostic d'ensemblage) : T4 2,926948 ; P92 2,816276 ; P93 2,761961 ; P94 2,749735. Ne pas comparer directement ce diagnostic à une MAE calculée seed par seed ou à Kaggle.

## Expériences nouvelles

1. CDF ordinale avec CDF de l'expert externe, effets partagés entre seuils, régression logistique pénalisée (trois forces de pénalisation), HGB monotone en seuil (deux tailles) et mélange lognormal conditionnel à deux composantes. Les mélanges de queue seuls et les noyaux de résidus ne battent pas P93. La moyenne des CDF nouvelles a MAE 2,814561 ; elle est complémentaire.
2. Champs de résidus de probabilité pour les seuils 0, 0,3, 2, 5, 10, 15 et 22 : HGB ordinal non spatial, prévisions internes groupées vendeur, puis krigeage régularisé des résidus et scores PIT des particuliers. Deux échelles géographiques plus une échelle avec interaction âge/km ; champ des professionnels par noyau excluant le vendeur de requête. Le pool CDF enrichi obtient 2,795466. Son complément à P93 est utile, pas son remplacement.
3. Expert ordinal direct additif entraîné sur 4 000 lignes avec références économiques et spatiales internes : MAE 3,096324 pour C=0,5. Non retenu.
4. Mélange ponctuel uniforme 2,784599 ; mélange par km absent 2,782256 ; pool CDF par km absent 2,784067. Choix conservateur : moyenne des deux derniers, 2,782366, avec intervalle conditionnel plus favorable que le seul mélange ponctuel.

### Recette finale

P = P93 (75 % médiane de CDF P93 et 25 % auxiliaire), N = médiane du pool ordinal/mélange nouveau, G = médiane du nouveau pool spatial.
- Point : km absent : 0,5 P + 0,5 N ; km présent : 0,5 P + 0,25 N + 0,25 G.
- Distribution : combiner CDF P93, CDF nouvelle, CDF géographique aux poids (0,4,0,5,0,1) si km absent, (0,55,0,2,0,25) sinon ; inverser à 0,5, puis 75 % de cette médiane et 25 % de l'auxiliaire P93.
- P94 = moyenne du point et de la distribution. Aucun autre réglage post-hoc sur le test.

## Segments (gain local en MAE contre P93)

| Groupe | n | P93 | P94 | Gain |
|---|---:|---:|---:|---:|
| Km manquant | 816 | 5,318133 | 5,279451 | 0,038682 |
| Km présent | 4184 | 2,303348 | 2,295363 | 0,007985 |
| Ancien négociable sans km | 492 | 6,045858 | 6,013819 | 0,032038 |
| Particulier | 2957 | 3,123212 | 3,107044 | 0,016168 |
| Professionnel | 2043 | 2,320836 | 2,312433 | 0,008403 |
| Y=0 | 1787 | 0,965991 | 0,979777 | −0,013786 |
| Y=0,3 | 542 | 1,060451 | 1,023463 | 0,036988 |
| Y>0,3 | 2671 | 4,371327 | 4,345283 | 0,026044 |

Le modèle dégrade légèrement la vraie masse zéro ; la cible n'est jamais accessible à l'inférence. Le segment sans km représente 16,32 % des lignes, environ 31 % des erreurs restantes de P94. Il n'est pas expliqué par une loi latente certaine.

## Diagnostic nouveau : courbe d'apprentissage de la calibration

Sur les 10 plis externes, mêmes sous-plis GroupKFold(5) de validation à environ 200 annonces, sous-échantillons emboîtés des vendeurs de calibration. Modèle témoin : une seule CDF HGB compacte avec références économiques et spatiales P93. Il ne s'agit pas du score P94 complet.

| Taille cible du sous-échantillon de calibration | MAE OOF |
|---:|---:|
| 200 | 2,968538 |
| 400 | 2,895086 |
| 600 | 2,861021 |
| 800 | 2,837653 |

Le passage de 200 à 800 enlève 0,130885 ; le passage de 600 à 800 enlève 0,023368. Il reste un effet taille notable au dernier point. L'extrapolation à 3 200 ou 4 000 est **non testée**. La taille de calibration est une piste mieux étayée que d'ajouter de nouveaux ensembles du même type.

### P95 proposé

Refactoriser la recette historique `research/campagne_p83_quater/run.py:worker` en fonction paramétrée train/query. Reprendre `s8_predict`, `b.p28.raw`, `adaptive`, `local_geometry`, `b.cdf_interval`, `b.quantile` et les 3 sous-plis PIT. Ne pas contourner le blocage de parité P91 : comparer S11, T3, T4 et local_level à un pli P83 archivé, dans l'environnement historique ; diagnostiquer toute divergence avant de prétendre à la reproduction exacte. Effectuer un pilote sur un seul pli extérieur. Dans ses 4 000 lignes d'entraînement, construire quatre plis internes groupés vendeur (3 000 train, 1 000 query) et générer pour les 4 000 lignes T4 hors pli, PIT, caractéristiques P93 et P94 honnêtes. Construire tous ces champs exclusivement sur le train interne. Une fois la calibration entraînée sur 4 000 lignes, l'évaluer sur les 1 000 lignes extérieures, sans utiliser leurs cibles dans aucune étape de fit, sélection ou normalisation. Comparer sur le même pli P94, un témoin 800 lignes issu des mêmes prédictions internes, et P95 4 000 lignes ; tenir compte de la différence de taille d'entraînement du modèle de base (3 000 vs 4 000). Si un gain important persiste, répliquer sur les autres plis, puis confirmation indépendante si disponible. Aucune optimisation sur cibles test ni leaderboard. Pas de promesse de 2,6 ou 2,3.

## Reproductibilité et fichier test

Les archives P83 et P93 n'ont pas été modifiées. Alignement IDs, T4, y et indices contrôlé ; chaque sous-pli est disjoint par vendeur. Les champs de P94 utilisent les 4 000 lignes externes et les labels internes hors pli ; aucun ID comme prédicteur, n_messages exclu. Pour l'assemblage des CDF, la médiane P93_CDF reconstruite est identique à l'archive sur les dix plis à 1e-7 près. Le package complet a reproduit le premier pli avec écart max P94 1,07e-14. Environnement Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0.

Le pipeline de prédiction utilise la recette archivée T4 du test et dix calibrateurs appris sur les 1 000 OOF externes, au lieu de 800 dans la validation ; risque de transfert. Le fichier possède 3 000 IDs alignés à sample_submission, deux colonnes id,discount, valeurs finies entre 0 et 100. Écart absolu moyen à P93 test 0,118136 ; maximum 2,726625. SHA-256 4d2be06ece58228929d34cc5f120b2815647905f76a6d5c252f7b1f52e449048.

Les GP peuvent atteindre des bornes d'optimisation. Les poids et le choix de modèle sont exploratoires. Le premier seed seul a un intervalle couvrant zéro ; aucune confirmation indépendante. Le classement public n'a pas été consulté ni modifié. **Aucune soumission Kaggle effectuée.**
