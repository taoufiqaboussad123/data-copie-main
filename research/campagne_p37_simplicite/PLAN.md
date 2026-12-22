# P37 · Retour à une prédiction directe

**Décision proposée — tester d'abord une régression médiane linéaire avec un seul indicateur de prix relatif.** Le calcul de cet indicateur demande deux médianes de prix affichés. Il ne demande ni modèle de prix, ni remise des autres annonces. Un témoin sans cet indicateur dira ce qu'il apporte. Une troisième configuration vérifiera si des interactions non linéaires justifient un modèle moins lisible.

Diagnostic du 16 décembre 2026. Aucun apprentissage, aucune prédiction candidate, aucun accès réseau. [Examen de chaque variable](VARIABLES.md) · [Résultats détaillés](diagnostic.json) · [Calculs reproductibles](diagnostic.py).

### Le test en quatre décisions

1. Corriger les unités du prix et de la cylindrée. Préserver la différence entre kilométrage nul et inconnu.
2. Rendre zéro sur les prix fermes et inclure leur erreur dans le score.
3. Sur les négociables, partir de huit champs. Ajouter une seule variable qui situe le prix par rapport à l'année puis au modèle du véhicule.
4. Comparer A et B sur les mêmes plis avant de juger l'intérêt du noyau non linéaire C. Geler les sorties avant toute comparaison à S9.

## 1. Ce que les données disent avant de choisir un algorithme

Le [kit officiel](../../README.md) décrit une voiture vendue par annonce. Il faut prévoir la remise en pourcentage du prix demandé. Une erreur de trois points coûte autant pour un véhicule à 50 000 MAD que pour un véhicule à 500 000 MAD. Le kit renvoie à Kaggle pour le règlement et le dictionnaire complets. Aucune copie exhaustive n'a été trouvée dans les fichiers locaux consultés. L'interprétation des colonnes repose donc sur le kit, les valeurs des deux CSV et les consignes reçues. Les règles absentes n'ont pas pu être vérifiées hors ligne.

### La bonne grandeur à prédire

La MAE est minimale pour une médiane conditionnelle. Les 5 000 observations contiennent 1 787 zéros et 542 remises de 0,3 %. La médiane globale est de 1,5 %, la moyenne de 5,234 %. Une régression directe en points respecte l'unité dans laquelle on est évalué.

| Type de vente | Annonces | Zéros | Remise médiane |
|---|---:|---:|---:|
| Professionnel, prix ferme | 608 | 95,2 % | 0 % |
| Particulier, prix ferme | 598 | 72,9 % | 0 % |
| Professionnel, prix négociable | 1 435 | 42,0 % | 0,3 % |
| Particulier, prix négociable | 2 359 | 7,2 % | 6,1 % |

**Choix minimal.** Rendre zéro quand le prix est ferme et apprendre une seule fonction sur les négociables. Zéro minimise la perte d'une constante chez les fermes des deux types. Cela ne prouve pas que zéro soit optimal pour chaque sous-groupe. Ces exceptions coûtent 2,01020 sur les fermes, soit 0,48486 de MAE globale. Le coût est inclus dans chaque comparaison. Pour atteindre 2,70 en local, il faudrait alors une MAE de 2,91927 sur les négociables.

### Le prix change de sens selon le point de comparaison

Le prix corrigé est fortement lié à l'année du véhicule (corrélation de rang de Spearman +0,741). Les voitures récentes sont généralement plus chères et leur remise est plus faible. En revanche, dans 18 des 20 années observées, le prix et la remise évoluent dans le même sens chez les négociables. Les très anciennes années ont peu d'exemples.

Comparons les 1 688 paires de négociables de prix différents, de mêmes marque, modèle, année, type de vendeur et statut de disponibilité du kilométrage. La plus chère a une remise supérieure dans 53,6 % des cas, inférieure dans 38,4 % et identique dans 8,0 %. L'écart médian est seulement de 0,35 point. Les paires partagent des annonces et ne contrôlent ni l'état exact ni le kilométrage réel. Ce résultat motive une comparaison de prix sans établir une causalité.

**Une transformation simple.** Soit P le prix normalisé et a l'année d'immatriculation, avec un groupe commun pour 2002 et avant, afin d'éviter des références de quelques annonces. Le modèle conserve par ailleurs l'année originale.

    U = log(P) − médiane des log-prix dans le groupe d'année a
    Z = U − médiane des U pour le même couple marque–modèle

Si la référence contient moins de cinq annonces de cette marque et de ce modèle réunis, utiliser Z = U. Les annonces fermes participent à ces deux statistiques de prix. Le premier centrage corrige les grandes différences entre générations, le second tient compte du niveau de prix habituel du modèle, toutes années confondues après centrage. On évite une cellule marque–modèle–année trop rare. Cinq est un choix de stabilité fixé pour ce test, sans recherche du meilleur seuil.

Par exemple, un prix de 120 000 pour une année où la référence vaut 100 000 paraît élevé. Si le même modèle se situe habituellement 20 % au-dessus de sa génération, Z est proche de zéro. Cette comparaison ne prétend pas estimer un prix de transaction.

**Mesure descriptive.** Dans chacun des cinq blocs 220319, les références de prix proviennent uniquement des quatre autres blocs. Aucun modèle ni aucune cible n'intervient dans ce calcul. Les corrélations utilisent ensuite les vraies remises des négociables.

| Prix examiné | ρ global | ρ professionnels | ρ particuliers | Min à max sur les 5 plis |
|---|---:|---:|---:|---:|
| Prix affiché corrigé | −0,129 | −0,032 | −0,188 | −0,182 à −0,083 |
| U, comparaison par année | +0,153 | +0,185 | +0,159 | +0,121 à +0,217 |
| Z, comparaison par année et modèle | **+0,219** | +0,271 | +0,204 | +0,188 à +0,253 |

| Quintile de Z, du plus bas au plus haut | n | Remise médiane | Remises ≤ 0,3 % |
|---|---:|---:|---:|
| 1 | 759 | 0,7 % | 48,9 % |
| 2 | 759 | 2,7 % | 40,6 % |
| 3 | 758 | 3,7 % | 33,0 % |
| 4 | 759 | 5,7 % | 27,0 % |
| 5 | 759 | 7,5 % | 22,4 % |

Le signe est positif dans les huit groupes vendeur × année ≤ 2011 ou plus récente × km renseigné ou absent, avec ρ de +0,116 à +0,384. Sans les petits prix ayant changé d'unité, ρ vaut encore +0,223. Les extrêmes des quintiles sont ordonnés dans chacun des cinq plis, avec des inversions intermédiaires dans trois plis. Le groupe le moins fourni compte 56 annonces. Aucune contrainte monotone n'est imposée.

**Limite essentielle.** Une corrélation marginale de 0,219 ne donne aucun gain de MAE. Z peut répéter une information que l'année et le prix fournissent déjà. Seule la différence entre les configurations A et B répondra à cette question.

### Des indicateurs redondants, et deux informations à préserver

| Corrélation avec la remise négociable | Ensemble | Professionnels | Particuliers |
|---|---:|---:|---:|
| Nombre d'annonces vendeur | −0,303 | −0,017 | −0,038 |
| Longueur de description | −0,206 | −0,011 | −0,019 |
| Ancienneté vendeur | −0,071 | +0,008 | −0,002 |
| Nombre de photos | −0,291 | −0,213 | −0,145 |

Le volume d'annonces sépare même parfaitement les types de vendeurs dans le train, avec des plages qui se recouvrent dans le test. La variable explicite de type vendeur est préférable à un seuil appris sur le volume. Les photos gardent une relation après séparation. De 0–2 à 6–10 photos, la médiane passe de 4,1 à 0 chez les professionnels et de 6,8 à 4,65 chez les particuliers.

L'entretien inconnu a une médiane de 5,4 %, entre « oui » (2,8 %) et « non » (6,1 %). Les remises médianes sont de 9,25 % si les km manquent, 1,5 % si les km sont à zéro et 3,8 % avec un kilométrage positif. Les confondre détruirait de l'information. Les observations sans km restent dans l'étude.

## 2. La pipeline proposée

### Entrées et nettoyage

1. Lire les colonnes utiles sur liste blanche. Garder l'identifiant à part pour l'alignement. Exclure la colonne de messages et tout ce qui en dépend dès la lecture. Aucune valeur de test ne sert à définir une transformation.
2. Multiplier les prix sous 1 000 par 1 000. Diviser les cylindrées au-dessus de 10 par 1 000. Les ruptures d'échelle sont documentées dans [la fiche variables](VARIABLES.md). Supprimer les espaces superflus des catégories. Conserver toutes les lignes.
3. Utiliser huit champs pour la régression de base. Les cinq mesures sont l'année, le log du prix corrigé, les km, la cylindrée corrigée et le nombre de photos. Les trois catégories sont le type de vendeur, la ville et l'entretien. Ajouter un indicateur binaire de km absent. Ne pas déduire l'âge à partir de la date du jour.
4. Pour B et C seulement, calculer Z avec la marque et le modèle comme clés. Aucune colonne d'identité de véhicule ou de vendeur dans le modèle. Le statut ferme détermine la règle de sortie. Au total B demande onze champs bruts, statut compris.
5. Ajuster l'imputation du km par la médiane des km observés dans l'apprentissage négociable. Conserver les zéros observés. Centrer et réduire les cinq variables numériques et Z si présent avec les statistiques de ce même apprentissage. Écart type nul remplacé par 1. Laisser l'indicateur en 0/1. Pour les trois catégories, absence explicite puis une colonne binaire par modalité observée dans ce train. Catégorie inconnue en validation représentée par des zéros dans le bloc correspondant.
6. Prédire directement la remise. Sur les négociables, borner la sortie à [0,100], sans arrondir. Sur les fermes, imposer zéro. Calculer la MAE sur toutes les lignes.

### Trois configurations au maximum

Un seul estimateur par configuration, sans mélange. La régression à vecteurs de support (SVR) est disponible dans scikit-learn. Avec epsilon = 0, sa perte par observation est exactement la valeur absolue de l'écart. La pénalité sur les coefficients empêche l'estimation de suivre librement toutes les observations.

| Essai | Modèle | Entrées | Question |
|---|---|---|---|
| A, témoin | SVR linéaire | Base | Jusqu'où vont les champs directement disponibles ? |
| **B, priorité** | **Même SVR linéaire** | **Base + Z** | La double comparaison de prix suffit-elle à améliorer la médiane ? |
| C, contrôle non linéaire | SVR à noyau gaussien exact | Base + Z | Les interactions implicites compensent-elles le coût et la perte de lisibilité ? |

Paramètres fixés avant apprentissage. Utiliser sklearn.svm.SVR avec epsilon=0, C=1, tol=0.001, shrinking=True, cache_size=256, max_iter=100000. Noyau linear pour A et B. Noyau rbf avec gamma='scale' pour C. Ces choix sont des points de départ, sans prétention d'optimalité. Aucun réglage interne. Si un solveur ne converge pas, signaler l'essai incomplet. Aucune substitution discrète.

Pour B l'objectif est ½‖w‖² + Σ|yᵢ − b − xᵢᵀw|. Il s'agit d'une régression médiane régularisée, avec une relation linéaire sur les variables transformées. C remplace le produit scalaire par une similarité continue et peut, par exemple, donner une pente de prix différente selon le vendeur. C reste un seul modèle. Les 3 000 négociables environ par apprentissage externe permettent d'envisager le noyau exact. Le risque principal est de rapprocher des véhicules trop différents ou d'avoir trop peu de voisins pertinents.

### Protocole à exécuter seulement après accord

- Reprendre dans l'ordre les cinq plis historiques KFold mélangés, graine 220319. Aucune autre partition. Les cinq validations comptent respectivement 753, 749, 766, 754 et 772 négociables, total 3 794. Vérifier les identifiants et masquer les cibles de validation.
- **Références de prix sans fuite.** Pour la validation, les deux médianes sont calculées sur les 4 000 lignes du train externe. Pour fabriquer Z dans ce train, utiliser les quatre blocs déjà présents à tour de rôle, chaque bloc recevant les statistiques des trois autres. Ce sont de simples agrégations de prix. Ne pas reprendre le Z global du diagnostic, car ses références incluraient des lignes de validation externe. Réutiliser le même Z pour B et C. Pour un éventuel ajustement final autorisé, les cinq blocs fourniraient les Z du train et les 5 000 annonces la référence d'inférence. La couverture des groupes change légèrement avec la taille du train.
- Appliquer les préparations du train négociable, ajuster une fois chaque configuration par pli et conserver les sorties hors pli. Aucun correcteur, empilement, vote, distillation ou sélection d'hyperparamètres. Budget proposé de 10 minutes CPU en temps écoulé pour les 15 ajustements, non chronométré. Arrêt sans conclusion comparative si incomplet.
- Mesurer d'abord la MAE globale. Comparaisons appariées B contre A et C contre B. Donner les cinq gains par pli et les MAE pour fermes, négociables, professionnels, particuliers, km absents, km connus et repli Z = U. Vérifier que les fermes donnent 2,01020 pour les trois modèles. Contrôler les sorties manquantes, l'ordre, les bornes et la convergence.
- **Règle de simplicité proposée.** Retenir B au lieu de A si le gain global atteint 0,01 et si au moins quatre plis sur cinq progressent. Comparer C au meilleur modèle linéaire ainsi retenu. Exiger 0,03 et quatre plis gagnés pour justifier la non-linéarité. Publier aussi les résultats bruts si les classements divergent. Ces seuils expriment un choix pratique de complexité.
- Une fois les trois sorties figées, comparer chacune à S9 archivée, sans la modifier. Aucun mélange. Pour envisager de remplacer S9, demander au moins 0,03 de gain global, quatre plis favorables et une borne basse positive. Calculer sur les écarts par annonce un bootstrap apparié de 5 000 tirages de vendeurs entiers avec remise, graine 370001, ratio des sommes pondéré par annonce. Pour les trois comparaisons à S9, borne unilatérale au quantile 0,05/3. L'incertitude reste descriptive car les prédictions sont figées, les plis se chevauchent en apprentissage et leur historique de sélection est long. Aucune soumission ne découle de ce test.

## 3. Ce qui avait été compliqué, et ce qui était utile

L'historique a été confronté à la proposition après l'examen des CSV. Le principe du prix relatif est ancien. La nouveauté recherchée est la combinaison précise d'un centrage robuste en deux étapes, d'un petit nombre de champs et d'une seule perte directe.

| Élément historique | Fait vérifiable | Décision pour ce test |
|---|---|---|
| [Références de prix historiques](../../kit/research_features.py) | Moyennes logarithmiques par modèle et par modèle-année. Le prix relatif historique se soustrait à une moyenne par modèle toutes années mélangées. | Centrer l'année avant de comparer les modèles. La médiane protège contre quelques prix extrêmes. |
| [P8](../campagne_p8/BILAN.md), [régression à splines](../../kit/research_four_hypotheses.py) | Splines et catégories nombreuses. P8 a aussi changé la cible en log du ratio de prix. | A et B utilisent une perte absolue en points avec pénalité quadratique, sans splines. |
| [P10](../campagne_p10/BILAN.md), [P23](../campagne_p23/BILAN.md) | Factorisation des résidus de prix net et valorisation hiérarchique. | Aucune matrice latente, aucune prédiction d'une valeur marchande. |
| [P20-C](../campagne_p20/BILAN_P20_C.md) et [code](../campagne_p20/run_p20c.py) | Noyau approximé par 128 composantes Nyström, régression quantile pénalisée L1, variables nombreuses avec prix auxiliaires. MAE 3,49269 contre 3,19155 pour P12 sur 170319. | C est une hypothèse secondaire. Noyau exact, pénalité quadratique et distance sur une représentation réduite. Le précédent négatif reste pertinent. |
| [P32](../campagne_p32/BILAN.md) | Les experts CatBoost utilisent encore la valorisation LightGBM et Ridge. Natif explicite à 3,23485 sur 220319. | Les essais d'expert unique ne répondent pas tous à la question de la suppression des auxiliaires. |
| [P34](../campagne_p34/PROTOCOLE.md), [résultats vérifiés dans P35](../campagne_p35_audit_fondamental_astra/RAPPORT.md) | L'extraction technique gagne 0,00582, sur trois plis. | Pas de traitement de texte pour le premier essai. |
| [P36 corrigée](../campagne_p36/BILAN.md) | Courbes avec A, B et D issus de Ridge et LightGBM. Modèle complet à 3,38950 et mélange à 3,20188, contre 3,09992 pour S9. Les fermes gardent S9. | C'est le précédent le plus proche pour B. Retirer les auxiliaires et les interactions construites est un pari incertain. La nouvelle règle ferme coûte environ 0,00172 global de plus que celle de S9. |

**Complexité évitable pour répondre à la question actuelle.** Trois branches de S8, sous-plis du correcteur, plusieurs approximations de prix, deux probabilités et neuf quantiles dans P22 compliquent l'attribution d'un gain. Le [finaliseur S8](../submission8/prepare.py) et [P22](../campagne_p22/run.py) permettent de le vérifier. Apprendre des modèles supplémentaires pour décider si une variable élémentaire est utile était inutile. Représenter le type de vendeur par plusieurs indicateurs indirects et multiplier les formes du même prix alourdit aussi le premier test.

**Ce qu'on ne peut pas conclure.** Les références de prix sont imparfaites, surtout sans kilométrage. P35 mesure une erreur absolue moyenne de log-prix Ridge de 0,253 sans km contre 0,149 avec km. Une variable bruitée peut cependant apporter une information indépendante. [P20-B](../campagne_p20/BILAN_P20_B.md) mesurait une perte de 0,03744 en retirant le correcteur de son propre témoin. La complexité a parfois payé. Une contre-performance de B ne permettrait pas d'attribuer la différence avec S9 au seul retrait des auxiliaires, car l'estimateur et les entrées changent aussi.

**Validation.** Les professionnels déjà vus représentent presque tous les professionnels du test, les particuliers sont nouveaux. Globalement, 40,86 % des lignes OOF retrouvent un vendeur connu contre 39,17 % du test. Pour Z, au moins cinq annonces de référence existent dans 84,8 % des cas hors pli et 87,8 % du test. L'intervalle interquartile de Z passe de [−0,155 ; +0,188] à [−0,148 ; +0,177]. Le KFold paraît raisonnable pour ces dimensions. Une séparation stricte par vendeur simulerait un autre usage. Ces chiffres ne valident pas la distribution conditionnelle cachée du test. Le risque le mieux établi concerne la réutilisation des mêmes plis pour sélectionner des idées. Aucun écart observé ici ne démontre à lui seul un surapprentissage de S9.

**Conclusion.** L'intérêt de B est de mesurer ce que vaut une comparaison de prix transparente avant d'ajouter des mécanismes plus coûteux. Aucun gain prédictif n'est établi. Aucune donnée ne permet de promettre une MAE de 2,70 ou d'inférer la méthode d'une autre équipe.

## Refaire le diagnostic uniquement

Depuis la racine du dépôt, exécuter la commande suivante. Elle lit les fichiers officiels, calcule des statistiques descriptives et régénère uniquement le JSON local. Le script n'importe aucun estimateur et n'exécute aucune campagne.

~~~powershell
.\.venv-windows\Scripts\python.exe -B research/campagne_p37_simplicite/diagnostic.py
~~~

La fonction positions calcule les médianes sur les seules colonnes autorisées. Le script vérifie aussi dix exemples par un second calcul direct, un cas avec référence et un cas de repli par pli. Les quintiles du rapport sont des regroupements descriptifs, jamais des prédicteurs. Les partitions 8173 et 9029 restent intactes.
