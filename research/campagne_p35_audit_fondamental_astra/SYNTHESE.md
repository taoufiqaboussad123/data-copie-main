# P35 · Pourquoi S9 manque de grandes remises

## Ce que je ferais ensuite

Je garderais S9 comme référence et je testerais d'abord **comment interpréter le prix quand le kilométrage est absent**. Ce test porte aussi sur les annonces à kilométrage connu, qui représentent la majorité de l'erreur. Aucun nouveau modèle n'a été entraîné pour cet audit.

Le score public de S9 est de **3,01505**. Sur les 5 000 annonces d'apprentissage, chaque annonce ayant été prédite par un modèle qui ne l'a pas vue, on obtient **3,09992**. On appelle ces prédictions « hors pli » ou OOF. C'est sur elles que nous pouvons examiner les erreurs, car les vraies remises du test sont inconnues.

## Une grande erreur peut être le prix d'une bonne décision

Imaginons cinq annonces impossibles à distinguer avec les informations dont on dispose. Les remises sont 0, 0, 0,3, 10 et 20 %. Leur moyenne est 6,06 %. Leur médiane est 0,3 %.

| Prédiction identique pour les cinq annonces | Somme des erreurs absolues | MAE |
|---|---:|---:|
| 0,3 % | 30,00 | 6,00 |
| 6,06 % | 35,76 | 7,152 |

La médiane manque la dernière remise de 19,7 points. Elle donne pourtant la meilleure MAE. Pour progresser, il faut trouver une information disponible **avant la vente** qui permette de distinguer les annonces où une grande remise est probable.

Dans le train, 1 787 annonces ont une remise nulle et 542 exactement 0,3 %. Presque la moitié des observations sont donc regroupées sur deux valeurs. Sur les 517 annonces à remise réelle d'au moins 15 %, S9 prédit trop bas dans 96 % des cas. Nous connaissons ce groupe uniquement après avoir vu le résultat. Relever toutes les prédictions ferait aussi monter celles des nombreuses petites remises.

## Où agir ?

- **Les annonces fréquentes comptent.** Les particuliers avec véhicule récent, prix négociable et km connus ont une MAE de 2,56. Comme il y en a 1 364, ils représentent à eux seuls 22,6 % de l'erreur totale.
- **Les annonces difficiles comptent aussi.** Les 492 voitures de 2011 ou avant, négociables et sans km, représentent 20,8 % de l'erreur. Pour atteindre 2,70 uniquement grâce à elles, leur MAE devrait passer d'environ 6,54 à 2,47.
- **Les niveaux intermédiaires méritent de l'attention.** Si S9 prédit 8 pour une vraie remise de 17, elle perd 9 points. Sept se trouvent entre 8 et 15 et deux au-dessus de 15. En découpant ainsi toutes les erreurs, 1,91 des 3,10 points se jouent entre 3 et 15.

## Pourquoi ne pas simplement mélanger davantage de modèles ?

Supposons que cinq modèles donnent 4, 5, 6, 7 et 8. Une moyenne pondérée avec des poids positifs ne pourra jamais prédire 15. Or, sur 379 annonces où S9 manque un dépassement de 15, les cinq modèles examinés en manquent ensemble 321.

On peut aller plus loin. Une inégalité mathématique donne une limite au gain de **tous les mélanges avec des poids identiques pour toutes les annonces**. Pour S8, P22, deux variantes P29 et CatBoost natif P32, le gain maximal sur ces OOF est de 0,01311 à l'arrondi près. Il faudrait 0,39992 pour atteindre 2,70. La limite concerne seulement ces prédictions déjà calculées.

Un « oracle » qui connaîtrait les réponses pourrait choisir des poids différents pour chaque ligne et atteindre 2,24. Il tricherait en regardant la vraie remise. Ce chiffre ne prédit aucun score futur.

## Le prix peut avoir deux significations

On compare le prix affiché à ce qu'un modèle de prix estime pour le véhicule. Si le prix est très bas, le vendeur a peut-être déjà fait une concession. Mais si le kilométrage manque, ce prix peut aussi refléter une usure qu'on ne voit pas.

À année et type de vendeur comparables, les véhicules affichés très sous la référence ont une fréquence de petites remises supérieure de **33 points** quand les km sont connus, et de **8 points** quand ils manquent. Cette comparaison est descriptive. Elle ne prouve pas que cacher le kilométrage change la négociation.

Je propose donc un modèle qui apprend une courbe commune reliant prix relatif et remise médiane. Il peut modifier cette courbe quand les km manquent, tout en limitant l'écart si les exemples sont trop rares. On le comparera au même modèle privé de cette possibilité. Le deuxième test étudierait séparément les chances de dépasser différents niveaux de remise, avec des paramètres communs pour éviter d'apprendre chaque seuil sur trop peu d'exemples.

Une seconde façon d'estimer le prix de référence donne des écarts de 27 et 12 points sur les mêmes annonces. La différence semble donc assez stable pour mériter un test. La campagne P34 qui a fourni ces estimations a aussi essayé d'extraire des informations de la version du véhicule. Sa meilleure variante gagne 0,00582 sur la MAE globale, avec trois plis favorables sur cinq. C'est insuffisant pour remplacer S9.

## Que peut-on espérer ?

Passer de 3,10 à 2,70 en validation locale demande une baisse de près de 13 % de l'erreur. **Aucune piste ne permet aujourd'hui de promettre ce gain.** Même un gain de 0,03 devra être régulier et résister aux contrôles, car les mêmes plis ont déjà servi à beaucoup de décisions. Le score public ne permet pas de savoir ce que les autres équipes ont fait.

[Rapport et démonstration](RAPPORT.md) · [Expériences proposées](PLAN.md) · [Chiffres reproductibles](DIAGNOSTIC.json)
