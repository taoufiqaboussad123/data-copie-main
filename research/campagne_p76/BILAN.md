# P76 — Audit fondamental de la stratégie

## Décision

Conserver S11, à 2,90427 sur le classement public et 2,99084 en
validation de développement. Aucun nouveau mécanisme n'a ici de preuve
suffisante pour justifier une campagne d'entraînement. Le diagnostic ne
démontre pas un plancher de performance. Les hypothèses ci-dessous sont
exploratoires et leur coût inclurait une nouvelle validation imbriquée.

## Ce que les succès ont en commun

| Transformation | Observation | Interprétation et limite |
|---|---|---|
| Unités | 63 prix et 229 cylindrées train concernés par les conventions P1 | Une grandeur physique comparable évite une rupture artificielle. La convention ne garantit pas chaque ligne. |
| Prix relatif | P38 observe un gain dans chaque famille directe comparée à son témoin | Le prix prend un sens en fonction du véhicule. La référence dépend du modèle et de la population. |
| Décote nette | Sur P3, 3,20607 contre 3,29366 pour le témoin ; S5 obtient 3,07324 sur Kaggle | La cible auxiliaire log(P(1−Y/100)) est reconstruite sur le train. L'écart à la valorisation estimée est utile. Ce prix net construit n'est pas une mesure indépendante de la valeur intrinsèque. |
| Géographie adaptative | P45 : 2,99084 contre 3,09992 pour S9 sur 220319 ; P46 : gains 0,11064 et 0,10800 sur deux autres découpages | Les remises des voisins d'autres vendeurs apportent un contexte local. S11 obtient 2,90427 publiquement, gain 0,11078 sur S9. L'effet causal du quartier n'est pas identifié. |

La logique commune consiste à comparer une annonce à une référence pertinente
pour son unité, son véhicule ou son contexte local. Une comparaison mal
définie peut confondre composition des véhicules, politique du vendeur et
géographie. Les scores publics ne permettent pas d'isoler causalement chaque
composante. Les nouveaux découpages portent sur les mêmes annonces et le
classement public ne couvre qu'une partie du test.

Sources [P1–P2](../campagne_01/RAPPORT.md), [P3](../confirmation_p3/BILAN.md),
[P38](../campagne_p38/BILAN.md), [P45](../campagne_p45/BILAN.md),
[P46](../campagne_p46/BILAN.md), [P71](../campagne_p71/BILAN.md).

## Hypothèses implicites à remettre en question

- S11 suppose que les voisins retenus sont informatifs pour l'annonce après
  rétrécissement vers la ville. La correction utilise leur moyenne, alors que
  la MAE est minimisée par une médiane conditionnelle. Cette règle empirique
  fonctionne, sans rendre sa forme optimale en général.
- Les annonces ne constituent pas des tirages indépendants. Un vendeur peut
  publier plusieurs véhicules et la composition du stock varie selon le lieu.
  Une corrélation spatiale peut aussi refléter ces compositions.
- Le prix affiché est choisi par le vendeur et peut dépendre de facteurs
  non observés. La cible est la remise enregistrée, pas la valeur du véhicule.
  Les masses à 0 et 0,3 peuvent refléter des pratiques de saisie ou de négociation.
- Le segment ancien, négociable, sans km compte 492 annonces et représente
  20,91 % de l'erreur absolue S11. Une erreur élevée ne garantit pas une
  correction médiane prévisible. P75 trouve une médiane des résidus de 0
  malgré une moyenne positive de 1,3571.
- Les intervalles réutilisant les mêmes annonces ignorent une partie de la
  sélection adaptative P0–P75. L'absence de gain prouvé ne démontre aucune
  limite théorique. Les partitions de confirmation restent préservées.

## Recherche de nouvelles structures

Les calculs descriptifs utilisent seulement les données officielles train et
les prédictions OOF P45. Les plis 220319 et les identifiants sont vérifiés.
Les cibles des voisins proviennent des autres plis et d'autres vendeurs.
Aucun modèle n'a été ajusté. Les tests sont exploratoires et ne constituent
pas une validation indépendante.

### 1. Fiabilité d'un voisinage entre vendeurs

La correction S11 dépend du nombre de voisins, mais 20 annonces de quelques
vendeurs peuvent apporter moins d'information que 20 vendeurs indépendants.
Une erreur type par grappes vendeurs peut représenter cette différence.
Le diagnostic ajouté après les premiers contrôles reconstruit S11 à moins de
10⁻¹⁰ et calcule cette erreur type à partir des remises voisines.

Sur 3 794 annonces négociables, 3 785 ont au moins deux vendeurs voisins.
Le nombre effectif médian de vendeurs est 18,18. À nombre de voisins,
amplitude et signe de correction comparables, la corrélation de rang entre
erreur type et gain S11 vaut −0,0093 sur 3 657 annonces. IC descriptif par
vendeur [−0,0400 ; 0,0217], par blocs spatiaux [−0,0498 ; 0,0314].
Les gains moyens des quartiles sont 0,2345 / 0,0879 / 0,0384 / 0,2156.
Ils ne suivent pas une progression monotone. La nouveauté serait une
fiabilité inter-vendeurs de la correction, différente d'une dispersion
globale propre au vendeur ou d'une densité spatiale. Le signal actuel ne
justifie pas d'entraînement prioritaire. Un futur test devrait confronter
un rétrécissement par nombre de vendeurs effectifs à celui de S11, sur des
plis imbriqués, sans sélection sur les résultats externes.

### 2. Concentration des vendeurs concurrents

La pression concurrentielle pourrait dépendre de la concentration des vendeurs
et pas seulement du nombre de véhicules similaires. Pour chaque annonce, le
diagnostic compte les autres vendeurs de même ville, marque, modèle et année
à ±3 ans. L'indice est la somme des carrés de leurs parts d'annonces.
Seulement 267 des 3 794 négociables ont au moins cinq références et deux
vendeurs. Après contrôle descriptif du nombre, type de vendeur et âge,
la corrélation de rang avec le résidu S11 est 0,0555 sur 246 lignes,
IC vendeur [−0,0706 ; 0,1781]. Les signes changent selon les plis.
La couverture faible et l'absence de signal stable rendent cette hypothèse
peu prioritaire. P7/P47 ont étudié le nombre et la similarité des voisins,
P41 le vendeur propre. Ici la question porte sur la concentration des
vendeurs concurrents. Un test futur comparerait nombre seul et nombre plus
concentration, avec repli vers le groupe ville/marque. Aucun gain n'est établi.

### 3. Lot de saisie chez un vendeur

Des annonces distinctes saisies dans un même lot pourraient partager une
pratique commerciale ou de saisie non observée. Des paires de même vendeur,
ville, classe d'âge et de prix, de modèles différents et dans le même pli
de validation ont été comparées. Sur 151 paires, une seule partage le mois,
jour et heure, aucune ne partage aussi le format photos/titre/description.
La permutation ne fournit pas de preuve exploitable. Cette hypothèse se
rapproche des effets vendeur P41 et du temps P49, mais vise le lot de saisie.
Les champs temporels sont trop grossiers pour identifier un lot. Ne pas
recommander de modèle de lot sur ces résultats.

## Contrôle de nouveauté et historique

L'index [P71](../campagne_p71/sources.json) et son
[bilan](../campagne_p71/BILAN.md) couvrent P0–P70. Les rapports P72, P73 et
P75 ont été vérifiés séparément. Aucun bilan autonome P74 n'a été retrouvé,
ce qui limite la vérification de son contenu. Les comparaisons ciblées ont
porté sur les représentations de prix, de version et de km, les corrections
de résidus, la géographie, les vendeurs et le temps.

- P4/P11/P34/P38/P50 étudient le texte et les caractéristiques techniques.
- P7/P47/P48 étudient la proximité, la densité ou les centres. P53/P54
  étudient les résidus et distributions locaux. P69 ajoute un champ spatial
  partagé, sans contrôle négatif par permutation réalisé.
- P41/P51 étudient le vendeur et ses historiques. P49 examine le temps.
  Aucun de ces résultats ne valide les trois mécanismes examinés ici.
- P5 proposait déjà la calibration par désaccord et P6 ne l'avait pas testée.
  P64 a testé le moyennage multi-graines. Cette piste n'est donc pas présentée
  comme une nouvelle hypothèse.

## Décision et limites

Le classement par faisabilité place la fiabilité géographique en premier,
la concentration concurrentielle en deuxième et les lots en dernier.
Aucune ne satisfait actuellement un critère empirique de gain crédible.
La priorité est de conserver S11 et de demander une décision avant tout
entraînement. Pour la première piste, une comparaison figée de rétrécissement
par nombre d'annonces contre nombre effectif de vendeurs serait le test le
moins coûteux, avec voisins construits uniquement dans les trains internes,
validation appariée et contrôles par vendeur et blocs spatiaux. Elle pourrait
échouer puisque le diagnostic de fiabilité est proche de zéro.

Les corrélations sont descriptives. Les paires et les voisinages se recouvrent,
les modèles des plis partagent des données et les analyses ont été choisies
après de nombreuses campagnes. Les intervalles conditionnent sur les
prédictions et les rangs observés. Aucun score Kaggle futur n'est inféré.

## Reproduction

Depuis la racine du projet, avec l'environnement local historique
`.venv-windows`, exécuter `python -B -X utf8 research/campagne_p76/diagnostic.py`
puis `python -B -X utf8 research/campagne_p76/geo.py`.
Les sorties sont [diagnostic.json](diagnostic.json) et [geo.json](geo.json).
Le script vérifie l'empreinte SHA-256 du train et l'alignement des plis.
Les durées observées sont environ 4,5 s et 1,9 s. Aucun accès externe,
entraînement, envoi Kaggle ou opération Git n'a été réalisé.
