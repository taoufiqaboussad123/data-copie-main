# P95 — Calibration imbriquée sur 4 000 annonces et spécialisation du kilométrage

## Résultat

| Modèle | Seed 84471613 | Seed 84471614 | Moyenne des MAE |
|---|---:|---:|---:|
| T4 | 2,944805 | 2,954446 | 2,949625 |
| P94 | 2,775730 | 2,789001 | 2,782366 |
| **P95** | **2,736795** | **2,766848** | **2,751822** |

P95 gagne 0,030544 MAE contre P94 (1,10 %) et 0,197804 contre T4 (6,71 %). Les dix plis sont favorables. IC bootstrap vendeur apparié à 95 %, moyenne des gains par annonce sur les deux seeds : [0,014142 ; 0,048190]. Seed 1 : [0,016558 ; 0,063054] ; seed 2 : [0,001882 ; 0,041196]. Les deux partitions réutilisent les mêmes 5 000 cibles ; les IC ne sont pas corrigés pour la sélection des variantes sur ces mêmes observations. Pas de confirmation indépendante.

La variante poids 50 % sur les km absents obtient 2,750867 mais seulement 9/10 plis et un intervalle moins favorable ; nous retenons la règle commune à 40 %. La moyenne des prédictions OOF des deux seeds donne 2,724710 pour P95, contre 2,749735 pour P94 et 2,926948 pour T4. Diagnostic d'ensemblage, non directement comparable à la moyenne des MAE ou au score public Kaggle.

## Limite de l'environnement

Pas de LightGBM, ni des versions historiques attestées (P83/T4 : pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, LightGBM 4.7.0 ; archive de soumission12). Ici Python 3.12.16, pandas 2.2.3, numpy 2.3.5, scikit-learn 1.8.0, scipy 1.17.0. Il n'est pas possible de reproduire exactement T4 dans cet environnement. Le contrôle P91 n'a pas été contourné : **P95 entraîne un nouveau modèle de base sklearn distinct, puis utilise T4/P94 archivés comme ancrages légitimes de requête.** Aucune CDF historique de P22 n'est prétendue reconstruite.

## Validation et apprentissage

Pour chaque pli P83, 4 000 lignes de référence, 1 000 lignes externes. Dans ces 4 000, quatre sous-plis GroupKFold disjoints par vendeur (3 000 de référence, 1 000 de requête). Pour chaque sous-pli, l'expert de base entraîne ses propres références économiques et spatiales sur les 3 000, notamment des sous-prédictions internes groupées pour les variables supervisées. Le modèle ordinal non spatial produit des probabilités OOF ; le PIT approximatif est calculé uniquement pour les références, puis sert à des champs de résidus multi-échelles ; aucun PIT historique n'est utilisé comme prédicteur. La requête reçoit des caractéristiques fixes calculées après masquage de discount et sans identifiants comme prédicteurs. Les voisinages professionnels excluent le vendeur de la requête. Les particuliers sont uniques. n_messages exclu dès la lecture.

| Calibration compacte identique | MAE |
|---|---:|
| 800 observations internes (sous-échantillon des vendeurs) | 3,098310 |
| 4 000 observations internes | 3,016361 |

Gain de taille 0,081949 sur le modèle témoin. Le modèle de base seul (3,082037) et le calibrateur 4 000 seul restent moins forts que P94. L'apport est complémentaire. Les probabilités de queue lognormale régularisée, apprises sur toute la référence mais avec un poids 3 pour les lignes km absents, s'avèrent complémentaires pour ce segment. Le modèle ordinal HGB à seuil partagé est appris sur ces 4 000 observations, avec monotonie au seuil ; au moment de la prédiction externe, son ancre est déplacée vers (P94+T4)/2. Ce déplacement s'applique aux trois premières prévisions ponctuelles et aux marges par rapport au seuil. Le reste des caractéristiques demeure inchangé. Ce transfert de domaine est volontaire, testé hors pli, et ne constitue pas une reproduction exacte de T4.

## Règle P95

- Si km absent : 60 % de P94 + 40 % de la médiane du spécialiste distribution lognormale hétéroscédastique (entraîné avec poids 3 pour km absent).
- Si km présent ET prédiction P94 > 0,3 : 60 % P94 + 40 % de la médiane ordinale ancrée sur la moyenne de T4 et P94.
- Sinon : P94 inchangé.

Les poids, seuil, groupes et modèle sont choisis après exploration des deux seeds. Ils ne sont pas confirmés par des données séparées. La variante km absent seule : 2,764078 ; avec ancre T4 seule et poids 25 % sur km connu positif : 2,755437 ; P95 : 2,751822.

Les autres variantes évaluées comprennent l'alignement T4, S11, T3, P94, le mélange des deux ancrages, les transformations identité/racine/asinh/log de la queue positive, modèles pondérés et non pondérés, et la régression LAD. Une tentative de transport PIT historique enrichi a été arrêtée au premier pli (aucun gain sur P94). Ne pas présenter ce pilote comme un rejet universel.

## Gains par segment

| Groupe | n (ou moyenne par seed) | P94 | P95 | Gain |
|---|---:|---:|---:|---:|
| Km absent | 816 | 5,279451 | 5,167392 | 0,112059 |
| Km présent | 4184 | 2,295363 | 2,280716 | 0,014646 |
| Km présent, prédiction P94 > 0,3 | 2286,5 | 3,271287 | 3,244485 | 0,026801 |
| Ancien négociable sans km | 492 | 6,013819 | 5,947389 | 0,066430 |
| Récent négociable sans km | 142 | 4,460472 | 4,341562 | 0,118909 |
| Prix ferme sans km | 182 | 3,933217 | 3,703156 | 0,230061 |
| Y=0 | 1787 | 0,979777 | 0,994745 | −0,014968 |
| Y=0,3 | 542 | 1,023463 | 1,014312 | 0,009151 |
| Y>0,3 | 2671 | 4,345283 | 4,279948 | 0,065335 |

Les groupes par vraie cible sont des diagnostics seulement. Le modèle se dégrade légèrement pour les vrais zéros. Le groupe sans km représente 16,32 % des observations et encore environ 30,65 % de l'erreur résiduelle.

## Inférence

Le test comporte 3 000 annonces. Générer la calibration sur 5 000 observations OOF (4 sous-plis GroupKFold 3 750/1 250), puis les caractéristiques de requête sur les 5 000 références. Utiliser T4 archivé et le candidat P94 déjà établi. Ce transfert de la taille 4 000 à 5 000 ainsi que le fait que P94 test soit une moyenne de 10 calibrateurs constituent des différences validation/inférence. Une décision basée sur P94 > 0,3 pourrait donc changer en composition au test.

Fichier vérifié par comparaison de l'ordre de tous les IDs avec sample_submission, deux colonnes id,discount, valeurs finies dans [0 ; 28,546442]. Changement moyen absolu contre le fichier P94 : 0,264576 ; max : 9,748990. SHA-256 : 60340a2572a9ef19192fece91f5e81be08b896ae5ae073dcb32f420705ccf13a.

Les modules livrés ont reproduit, sur les caractéristiques archivées du premier pli pilote, les prédictions P95 à 5,23e-8 près, l'ordinal à 7,1e-15. Le spécialiste lognormal se distingue intermédiairement de 2,85e-6 (le contrôle strict de 1e-7 sur ce composant a échoué ; la décision P95 finale, elle, respecte 1e-7). Pas d'affirmation de parité binaire ni de reproduction complète des dix plis par le package réassemblé. Le candidat et toutes les évaluations de l'expérimentation ont néanmoins été exécutés sur les CSV officiels. Aucune soumission effectuée.

## P96 prioritaire (à exécuter dans l'environnement historique Codex)

Le signal de taille est désormais confirmé sur un modèle témoin (0,08195 entre 800 et 4 000). Le principal chantier est de remplacer notre approximation du modèle de base par le **véritable T4 interne** pour mettre ce gain de taille au service du meilleur ancrage.

1. Refactoriser research/campagne_p83_quater/run.py:worker en fonction train/query (copie séparée, archives inchangées). Utiliser les mêmes fonctions s8_predict, b.p28.raw, adaptive, local_geometry, cdf_interval, quantile ; PIT avec trois sous-plis.
2. Vérifier d'abord S11, T3, T4, local_level, PIT et indices contre un pli P83 archivé (1e-8). Si échec, arrêter le protocole exact et diagnostiquer versions, ordre d'import, graines, indices et fichier d'origine.
3. Pilote pli 84471613/1 : quatre prédictions T4 internes groupées vendeur dans les 4 000 références. Toutes les références économiques/spatiales et les PIT sont reconstruits uniquement à partir des 3 000 références propres à chaque sous-pli.
4. Former les caractéristiques des calibrateurs P94 et P95 avec le vrai T4 OOF, et valider sur le pli externe jamais vu par ce calibrateur. Comparer même convention, 800 vs 4 000 labels, P94 et P95. Si gain réel, répliquer dix plis et prévoir confirmation indépendante si disponible. Le coût par pli sera supérieur au surrogate. Aucun score 2,6 ou 2,3 garanti.
