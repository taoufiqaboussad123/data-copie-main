# P76 · Complément économique sur la remise négociée

**NHXDS · 18 décembre 2026 · Diagnostic descriptif hors pli, sans entraînement**

[Audit initial](../BILAN.md) · [Script autonome](audit.py) · [Contrôles](controle.json) · [Protocole à autoriser](PROTOCOLE_PROPOSE.md)

## Conclusion

**H2 est la seule hypothèse qui justifie encore un test ciblé.** Le rang du prix parmi les substituts techniques est associé à la direction de l'erreur de S11, y compris quand les références viennent d'autres villes. Si l'on exige aussi un kilométrage proche, un petit signal local subsiste. Le contrôle spatial reste incertain et les décalages constants fondés sur cet indicateur ont très peu de potentiel.

| Hypothèse | Ce que permettent les observations | Décision |
|---|---|---|
| H2 · alternatives | Compter des offres comparables observées, puis distinguer rang général et écart local | Un test conditionnel avec témoin hors ville, si autorisé |
| H3 · signalisation | Mesurer l'écart à la présentation habituelle d'un véhicule comparable | Conserver en diagnostic. Peu de valeur supplémentaire démontrée face aux niveaux bruts |
| H1 · Heckman | Décrire la population vendue et la sélection des seules remises positives | Pas de modèle de sélection des ventes identifiable avec ces CSV |
| H4 · Nash | Écrire des restrictions économiques et des scénarios compatibles | Pas d'estimation interprétable d'un pouvoir individuel |

Le terme « concurrence » désigne ici une **hypothèse sur un échantillon de ventes observées**. Le [kit officiel](../../../README.md) décrit des véhicules vendus. Il ne fournit ni inventaire des invendus, ni durée d'exposition, ni date de retrait, ni ensemble des offres réellement vues par l'acheteur. Deux publications du même mois n'ont pas nécessairement coexisté. Les comparables peuvent inclure des publications postérieures à la requête. Les mesures sont rétrospectives et ne reconstruisent pas le choix en temps réel.

## 1. Cadre d'analyse

- 5 000 lignes du train officiel uniquement. Les 3 794 négociables constituent la population principale. Les 1 206 prix fermes restent dans les descriptions de sélection et peuvent être des alternatives d'achat.
- Cinq plis de développement 220319 vérifiés contre les prédictions archivées [P45](../../campagne_p45/run.py) et [P36](../../campagne_p36/model.py). MAE S11 reproduite à 2,990841562. Aucun test Kaggle ni bloc de confirmation lu. Les identités commerciales pseudonymes servent uniquement à l'exclusion du même vendeur, au comptage et au rééchantillonnage. Aucun identifiant d'annonce ni message ne sert de variable. Les sorties sont agrégées.
- Chaque annonce est comparée aux 4 000 lignes des quatre autres plis, en excluant tout son vendeur. Les références d'offre et de présentation sont construites **sans remise ni prédiction**. La cible et les sorties OOF sont jointes ensuite. Le prix affiché de la requête intervient seulement après sélection des comparables. Prix < 1 000 multiplié par 1 000, cylindrée > 10 divisée par 1 000, selon la convention historique.
- Résidu e = Y − S11. Pour la MAE, une hausse locale de la prédiction aide si Pr(e > 0 | X) dépasse 1/2. Avec des égalités, un signe moyen positif ne suffit donc pas. Le signe prend les valeurs −1, 0 et +1. On examine également le résidu, sa valeur absolue et la remise.
- Les associations conditionnelles sont des corrélations de rang centrées dans chaque cellule de pli, type de vendeur, année ≤ 2011, km manquant, A et D. A et D sont les écarts logarithmiques aux valorisations Ridge affichée et LightGBM de marché, discrétisés à −0,12 et +0,12. Le contrôle supplémentaire B distingue la concession logarithmique auxiliaire de part et d'autre de 0,05. Les cellules doivent avoir au moins dix observations et de la variation de l'indicateur. Les tableaux précisent les contrôles allégés pour les faibles supports et les tranches d'effectif pour les comptes. Les rangs des erreurs servent exclusivement à la description, jamais à construire les références.
- Les intervalles descriptifs à 95 % rééchantillonnent 2 000 fois soit les vendeurs, soit des cellules ville × coordonnées par pas de 0,04°, à références et rangs fixes. Ils ne couvrent ni le réentraînement, ni les comparaisons multiples, ni toute la dépendance de voisinage. Le filtre km et ses contrôles approfondis ont été examinés après le premier diagnostic. Aucun test confirmatoire ni gain de modèle n'est revendiqué.

## 2. H2 · Quelles alternatives le marché observé offre-t-il ?

### Définir la substituabilité avant d'observer les prix

La substituabilité réelle dépend des préférences, du budget et du périmètre de recherche de l'acheteur. Ils ne sont pas observés. On encadre donc le problème avec plusieurs ensembles plausibles. Tous exigent même ville, vendeur différent et millésime à ±3 ans. Toute caractéristique requise manquante empêche de certifier la correspondance.

| Définition | ≥ 1 référence | ≥ 5 références et ≥ 2 vendeurs | ≥ 10 références |
|---|---:|---:|---:|
| P76 · même marque-modèle, négociables | 2 096 | 267 | 62 |
| Même marque-modèle, prix fermes inclus | 2 341 | 378 | 97 |
| Même marque-modèle, boîte, carburant et km à ±40 000 | 1 079 | 65 | 13 |
| Carrosserie, carburant et ratio de cylindrées ≤ 1,25 | 3 151 | 2 422 | 1 847 |
| **Fonctionnel · précédent + même boîte** | **3 024** | **2 061** | **1 435** |
| Fonctionnel sans la même marque-modèle | 2 958 | 2 004 | 1 358 |
| Fonctionnel + deux km connus à ±40 000 | 2 304 | 1 296 | 806 |
| Fonctionnel + même mois de publication | 2 057 | 575 | 218 |

[Couverture et concentration](couverture.csv)

Le critère fonctionnel est un compromis de mesure, sans barème automobile externe. Il couvre 54,3 % des négociables au seuil de cinq et deux vendeurs. Parmi les éligibles, le nombre médian d'alternatives vaut 14. En moyenne par requête, 94,4 % des alternatives sont d'un autre modèle ou d'une autre marque. L'élargissement peut confondre des niveaux de gamme différents. Ne disposer d'aucune référence ne signifie pas disposer d'un monopole.

### Les six familles d'indicateurs

Pour m alternatives locales de prix Pⱼ, le prix de la requête étant Pᵢ, on calcule les mesures suivantes.

| Dimension | Mesure et observation |
|---|---|
| Substituts | m et nombre de vendeurs distincts. 770 annonces ne trouvent aucun comparable fonctionnel. |
| Alternatives moins chères | Nombre de prix strictement inférieurs, nombre de vendeurs les proposant et fraction de prix ≤ 90 % de Pᵢ. Sur 2 061 requêtes éligibles, 1 967 ont une alternative moins chère et 94 n'en ont aucune. En moyenne 41,7 % des offres sont au moins 10 % moins chères. |
| Rang local | R = (nombre de prix inférieurs + moitié des égalités) / m. Le nombre de moins chères, sa fraction et le rang sont presque la même information à effectif fixé. Les égalités comptent sur la grille des prix. |
| Rareté | Log de la part du groupe technique dans les autres villes divisée par sa part locale. Chaque part vaut (nombre comparable + 0,5)/(nombre total + 1), après exclusion du vendeur. Un indice positif traduit une sous-représentation dans l'échantillon local. |
| Dispersion | Écart interquartile des log-prix de référence. Médiane de 0,484 sur les marchés fonctionnels éligibles, soit un rapport Q75/Q25 d'environ 1,62. Avec km proches, 0,397, soit 1,49. L'hétérogénéité reste importante. |
| Concentration | HHI = Σ(nᵥ/m)², équivalent en vendeurs 1/HHI, et fréquence des paires de même vendeur C = (m × HHI − 1)/(m−1). Cette dernière vaut zéro si chaque offre vient d'un vendeur distinct. |

### Le test central sépare prix général et concurrence locale

Les mêmes critères techniques sont appliqués aux autres villes, sans le vendeur de la requête. On exige au moins dix offres hors ville pour les comparaisons de rang. Un prix élevé crée mécaniquement de nombreuses alternatives moins chères, même si le lieu n'a aucune importance. La quantité pertinente est donc l'excès local, par exemple ΔR = R_ville − R_ailleurs. Les autres villes ne sont pas un groupe causal d'acheteurs. Elles fournissent un témoin de positionnement du véhicule.

| Indicateur fonctionnel | n après contrôles | ρ avec signe de e | Intervalle spatial à 95 % |
|---|---:|---:|---:|
| Nombre de comparables | 3 156 | +0,035 | [0,003 à 0,069] |
| Rareté locale | 3 156 | −0,004 | [−0,039 à 0,031] |
| Nombre de vendeurs moins chers, par tranche de m | 573 | +0,015 | [−0,067 à 0,091] |
| Part strictement moins chère | 1 387 | +0,075 | [0,026 à 0,124] |
| Part au moins 10 % moins chère | 1 387 | +0,066 | [0,021 à 0,112] |
| Rang local | 1 377 | +0,069 | [0,019 à 0,118] |
| Rang hors ville, mêmes requêtes | 1 377 | +0,080 | [0,038 à 0,124] |
| **Rang local moins rang hors ville** | **1 377** | **+0,013** | **[−0,051 à 0,070]** |
| Dispersion | 1 387 | +0,014 | [−0,040 à 0,068] |
| HHI par tranche de m | 573 | −0,004 | [−0,074 à 0,068] |
| C par tranche de m | 537 | +0,053 | [−0,021 à 0,130] |

[Associations](associations.csv) · [Profils](profils.csv) · [Sensibilités](sensibilite.csv)

Pour les 460 annonces du quart inférieur du rang, la médiane du résidu vaut −0,143, contre +0,391 pour les 435 au-dessus de 75 %. La remise médiane passe de 1,4 à 5,8 %. Les groupes ont aussi 24,8 % contre 5,7 % de km absents. Une comparaison brute mélange donc positionnement, disponibilité du km et composition des véhicules.

**Contrôle à taille égale.** Pour chaque requête éligible, on tire sans remise 49 échantillons hors ville de taille m, sans remplacement dans chaque tirage. Même population, mêmes contrôles. L'association locale de +0,0688 est dépassée ou égalée dans 29 des 49 tirages. La médiane hors ville vaut +0,0746. Cette fréquence n'est pas une p-valeur. L'avantage propre de la localité n'apparaît pas dans ce contrôle. [Tirages](hors_ville.csv)

**HHI.** Sur les 267 cas de P76, 236 n'ont aucune répétition de vendeur. Sur 2 061 fonctionnels, il en reste 1 119. La corrélation de rang HHI–m atteint −0,991. Quand les vendeurs sont tous distincts, HHI = 1/m exactement. À effectif exact donné, HHI et C ont le même ordre. Le coefficient conditionnel devient +0,039 sur 640 cas lorsque l'on fixe pli, vendeur-type et m exact. Aucun HHI ≥ 0,5 parmi les éligibles. L'effet d'une forte concentration est donc hors de portée de ces groupes. Les parts observées sont des parts d'annonces vendues, sans mesure de part de marché réelle.

### Seule piste résiduelle · comparer les kilométrages

Parmi 1 296 annonces avec au moins cinq références fonctionnelles à ±40 000 km et deux vendeurs, 1 260 ont dix références hors ville, 787 entrent dans les cellules suffisamment fournies. Le filtre exclut les absences réelles de km.

| Sur ces mêmes 787 lignes | ρ signe, références avec km proches | ρ signe, références sans filtre km |
|---|---:|---:|
| Rang local | +0,069 | +0,068 |
| Rang hors ville | +0,073 | +0,052 |
| ΔR | +0,069 | +0,044 |
| Excès local de part strictement moins chère | **+0,076** | **+0,043** |

Le dernier indicateur avec filtre km donne +0,064 / +0,023 / +0,159 / +0,082 / +0,031 par pli. L'intervalle vendeur est [0,014 à 0,143] et celui par blocs spatiaux [−0,003 à 0,155]. Retirer le troisième pli ramène le coefficient à +0,051. Retirer successivement une ville donne +0,074 à +0,119. Les deux mesures de rang et de part sont très proches et ne constituent pas deux réplications indépendantes.

**Dominance partielle.** Parmi les alternatives techniquement comparables dont le km est disponible, on demande prix strictement inférieur, année au moins aussi récente et km au plus égal. Avec cinq références renseignées et dix ailleurs, 960 requêtes sur 1 667 ont au moins une telle alternative. L'excès local de leur part a une association de +0,003 sur 1 242 cas utilisables. Avec le filtre supplémentaire de ±40 000 km, +0,060 sur 787, dont un pli négatif. D'autres dimensions de qualité restent inconnues.

**Temps.** Restreindre au même mois donne ΔR de corrélation −0,030 sur 310 observations contrôlées avec un ajustement allégé. Les effectifs, les cellules et le calendrier diffèrent. Le mois le plus fréquent compte 1 264 lignes et le moins fréquent quatre. Ce contrôle ne démontre ni simultanéité ni absence de concurrence.

**Potentiel chiffré.** Sur les 1 260 éligibles, scinder l'excès de part strictement moins chère en trois intervalles aux seuils −0,10 et +0,10 donne des résidus médians de 0, 0 et +0,1235 point pour 236, 745 et 279 lignes. Même avec connaissance des réponses, le meilleur décalage constant non borné dans chaque intervalle ne gagnerait que **0,000259 point sur les 5 000 annonces**. La même borne pour trois tranches du rang local vaut 0,00317. Calcul par ordre statistique, sans ajustement ni nouvelle prédiction. Cette borne concerne seulement ces décalages fixes. Elle ne limite pas un apprentissage d'interactions. 

[Contrôle km](controle_km.csv) · [Dominance](dominance.csv) · [Bornes rétrospectives](bornes.csv)

## 3. Qu'est-ce qui a déjà été testé ?

| Travail et code | Référence réellement utilisée | Différence avec H2 |
|---|---|---|
| [P7 · support](../../campagne_p7/market_support.py) et [intégration](../../campagne_p7/density_integration.py) | Comptages marque-modèle à ±2 ans, filtre de ratio de prix ≤ 1,25 et km transformés proches ou absents ensemble. Distance mélangeant année, prix, km, marque, modèle et pénalité de ville. Deux variables intégrées, log du support technique avec filtre de prix et médiane des cinq distances minimales. | P7 contribue directement à la question du support. La ville n'est pas une frontière stricte de ce comptage. Ici le prix ne filtre pas les candidats, leur position sous le prix demandé est mesurée après sélection et comparée à l'extérieur. |
| [P47](../../campagne_p47/run.py) | Vingt plus proches géographiquement à moins de 0,04°, même ville, négociables, autre vendeur. Repondération des **remises** selon écart de log-prix, année, marque-modèle ou profil vendeur/km. Prix-âge perd 0,07378 contre S11. | La sélection géographique précède la similarité dans P47. H2 cherche dans toute la ville, sans plafond à vingt et sans utiliser leurs remises. Les prix fermes sont des alternatives possibles. |
| [P48](../../campagne_p48/run.py) | Quartiles de distance au centre médian et densité à 0,02° hors vendeur. Moyennes de remise par zone rétrécies vers la ville. Gain densité 0,00352. | La densité est une mesure d'intensité géographique. Elle ne distingue pas les offreurs distincts de véhicules interchangeables ni leurs prix. |
| [Variables historiques](../../../kit/research_features.py) | Moyenne de log(1+prix) marque-modèle et marque-modèle-année, retrait de la ligne pour l'apprentissage, repli vers moyenne globale. Différence explicite price_vs_model sur le modèle. | Un niveau central ou un écart ne compte pas les solutions moins chères. L'ancien retrait d'une ligne ne constitue pas une exclusion complète du vendeur. |
| [P37](../../campagne_p37_simplicite/run.py) et [P38](../../campagne_p38/PROTOCOLE.md) | Z retranche au log-prix la médiane de l'année, plancher 2002, puis le décalage médian marque-modèle si au moins cinq observations. A, B et D suivent d'autres valorisations hors pli. | H2 compare deux distributions dans des villes différentes, sans estimer un prix de transaction. L'analyse conditionnelle ne démontre pas une indépendance vis-à-vis de toutes les fonctions de Z, A, B, D. |
| [P68](../../campagne_p68/RAPPORT.md), [P70](../../campagne_p70/BILAN.md), [P75](../../campagne_p75/PROTOCOLE.md), [P77](../../campagne_p77/BILAN.md) | Rangs techniques, copule, rapport à la référence hiérarchique chez les anciens sans km, puis distributions des prix affichés et nets sur une hiérarchie nationale, jusqu'à 40 voisins pour P77. | Le rang lui-même est ancien. L'objet nouveau est l'excès **local** de solutions moins chères face au même groupe externe, avec identités commerciales distinctes et contrôle à effectif égal. |
| [P76 initial](../diagnostic.py) | HHI sur 267 cas, corrélation conditionnelle avec le résidu +0,0555, intervalle vendeur [−0,0706 à +0,1781]. | Les 267 sont reproduits. Le nouveau diagnostic élargit les ensembles et sépare la répétition d'un vendeur du nombre d'offres. La corrélation initiale porte sur e, les cellules du présent audit sont différentes. |

## 4. H1 · La sélection de Heckman est-elle identifiable ?

**Sélection dans le fichier.** Soit S = 1 si une annonce aboutit à une vente observée. Le modèle classique écrit S = 1{Zγ + u > 0} et Y* = Xβ + ε. Avec des erreurs normales corrélées, la moyenne conditionnelle des ventes observées contient ρσ φ(Zγ)/Φ(Zγ). Ici, aucune ligne S = 0 n'est fournie. Impossible d'estimer la première équation de vente ou le ratio de Mills correspondant. Le test sans cible n'est pas un échantillon d'invendus. Aucune variable officielle ne fournit une exclusion crédible qui modifierait uniquement l'observation de la vente.

**Positivité de la remise.** Les 5 000 cibles sont renseignées. Il y a 1 787 zéros, 3 213 valeurs positives dont 542 à 0,3. Pour les négociables à km connus, le zéro touche 41,7 % des professionnels et 7,3 % des particuliers. Parmi les positifs, leurs médianes sont 4,7 et 6,0. Les zéros comptent dans la perte. Ils n'indiquent pas qu'une réponse a été censurée ni que la négociation n'a pas eu lieu. Ni le prix ferme ni les photos ne sont justifiés comme variables d'exclusion. [Sélection](selection.csv)

**Conséquence.** Prédire parmi les ventes observées est l'objectif naturel du challenge. Même si une sélection économique existe en amont, corriger vers toutes les annonces pourrait nuire à cet objectif. Le Heckman de moyenne ne fournit pas directement une médiane MAE. Pour D = 1{Y > 0}, avec q = Pr(D = 1 | X), la médiane du mélange est zéro si q ≤ 0,5 et sinon le quantile positif de rang 1−0,5/q. P22 traite déjà cette décomposition. Ne pas attribuer à ce modèle une identification de la sélection de vente. **Arrêt H1 sur les données disponibles.**

## 5. H3 · Révéler plus ou moins d'information qu'attendu

**Hypothèse.** Une annonce étonnamment peu documentée pourrait accroître l'incertitude de l'acheteur et modifier ses concessions. Elle pourrait également refléter une convention de saisie. Il n'existe pas de mesure indépendante de qualité, de sincérité ou d'information réellement lue.

**Mesure.** Pour chaque négociable, prendre le type de vendeur, la carrosserie, le carburant et l'année à ±3 ans, avec dix références minimum hors pli et hors vendeur. Les niveaux nationaux couvrent 3 245 annonces, ceux de même ville 1 804. Le champ étudié ne sert jamais à exiger sa propre présence. Soustraire la médiane des photos, de log(1+longueur de description), de la longueur du titre ou du nombre de champs présents parmi km, entretien, version, couleur, portes, sièges. Pour une disponibilité binaire, soustraire sa fréquence attendue. L'information absente n'est pas automatiquement réputée défavorable.

**Faits.** Avec moins de photos que prévu nationalement, 1 410 annonces ont 14,6 % de zéros et une remise médiane de 5,2. Avec plus de photos, 1 399 annonces ont 26,7 % de zéros et une médiane de 3,0. Les médianes de résidu de S11 sont pourtant +0,053 et 0. À échantillon commun, voici les associations de rang conditionnelles avec le signe du résidu.

| Mesure | n | Niveau brut | Écart à l'attendu national |
|---|---:|---:|---:|
| Photos | 2 615 | −0,0335 | −0,0329 |
| Log-longueur de description | 2 615 | −0,0371 | −0,0377 |
| Nombre de champs présents | 3 000 | −0,0212 | −0,0172 |

Pour le nombre de champs et le km, le contrôle d'absence km est retiré afin d'éviter de fixer directement une partie de la mesure. À nombre de photos identique, l'écart national donne +0,013 sur 480 annonces. Pour la ville, photos relatives −0,0505 sur 1 148, intervalle spatial [−0,106 à +0,002]. Le lien du nombre de champs relatif avec la taille de l'erreur (−0,117) est supérieur à celui avec sa direction (−0,017). La documentation peut indiquer la difficulté sans permettre une correction. **H3 ne franchit pas le filtre de valeur ajoutée.**

[Écarts](information.csv) · [Comparaison sur mêmes observations](info_comparee.csv) · [Profils](info_profils.csv)

## 6. H4 · Que peut-on identifier du pouvoir de Nash ?

Notons P le prix demandé, T = P(1−Y/100) le montant reconstitué, V la valeur maximale nette pour l'acheteur et C le minimum net du vendeur, options extérieures comprises. Sous utilité linéaire, accord intérieur et V > C, maximiser (V−T)^β (T−C)^(1−β) donne T = (1−β)V + βC. Plus le pouvoir acheteur β est élevé, plus T se rapproche de C.

**Non-identification constructive.** Pour tout β dans ]0,1[ et tout surplus s > 0 assez petit, V = T + βs et C = T − (1−β)s donnent exactement le même T. Même si l'on impose arbitrairement V = P, la seule équation est Y/100 = β(1−C/P). Une remise de 10 % est compatible avec β = 0,25 et C/P = 0,60, ou avec β = 0,50 et C/P = 0,80. La règle de prix demandé peut être stratégique. Les zéros et le plancher rendent l'inversion encore plus fragile.

Les alternatives H2 ne sont pas les options réellement accessibles à l'acheteur. Elles peuvent influencer le prix initial et les deux réserves. Aucun instrument exclusif ou surplus observé n'est établi. Un réseau apprenant V, C et β sur cette seule cible pourrait renvoyer des paramètres différents à prédictions identiques. Une pénalisation choisirait une solution par convention. **Aucun modèle de pouvoir individuel n'est proposé.** Une sensibilité à des valeurs imposées de β serait un scénario, sans preuve d'amélioration prédictive.

## Reproduction

Depuis la racine, `.\.venv-windows\Scripts\python.exe -B -X utf8 research/campagne_p76/complement_economique/audit.py`. Le script ne lance aucun ajustement. Il régénère uniquement les sorties agrégées du présent dossier. Les cellules vides indiquent une mesure non définie ou trop peu soutenue. Les contrôles, plis et empreintes figurent dans [controle.json](controle.json). Les références historiques ne sont pas modifiées. Le [protocole futur](PROTOCOLE_PROPOSE.md) reste sans exécution.
