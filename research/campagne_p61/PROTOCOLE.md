# P61 · diagnostic de liens entre annonces

Train officiel seulement. Aucun entraînement, aucune consultation du test ni des partitions réservées. Les remises et résidus S11 interviennent après la définition des liens, jamais pour les construire. Les liens sont des indices de réidentification, sans identifiant physique de référence.

## Règles descriptives fixées avant calcul

- Paires de base partageant marque, modèle et année normalisés. Version normalisée par casse, accents et ponctuation. Prix selon la conversion historique, cylindrée normalisée. Distance géographique de Haversine sur les seules coordonnées officielles.
- Lien strict présumé identique si version renseignée identique, carburant et boîte renseignés identiques, cylindrée connue à 0,05 L près, km connus à 500 km près, prix à 3 % près, même ville et distance ≤ 1 km, au moins 8 équipements comparables et au plus 1 différence. Ces critères restent des proxys.
- Lien possible si les critères techniques précédents sont satisfaits hors km connu, avec km absent pour au moins une annonce. Ne pas le considérer comme fiable. Décrire séparément mêmes vendeurs et vendeurs distincts.
- Les autres paires sont des comparables techniques, pas des identités. Pour chaque lien strict du même pli S11, chercher un témoin non strict partageant une annonce, le pli, la relation vendeur, la classe de distance kilométrique (0–500 / 501–2 000 / 2 001–10 000 / >10 000), de prix relatif (≤1 % / ≤3 % / ≤10 % / au-delà) et géographique (≤0,1 / ≤1 / ≤5 / >5 km). Départager par proximité des distances puis indice. Exiger carburant et boîte identiques renseignés. Un témoin peut être réutilisé, sa couverture sera indiquée.
- Étudier les écarts absolus de remise et de résidu S11, les corrélations symétriques et les signes, sur les paires du même pli uniquement. Les deux cibles sont ainsi absentes du train ayant produit S11. Rapporter séparément les paires négociables, pour éviter l’effet mécanique des prix fermes.
- Les paires et vendeurs peuvent être liés. Les contrastes restent descriptifs. Un bootstrap par composantes de vendeurs reliés est envisagé si au moins 10 composantes et aucune ne dépasse 25 % des paires appariées. Les absences de support restent explicites.

P18 modélisait des différences entre véhicules comparables de vendeurs différents, avec un écart de km jusqu’à 30 000. P5 comptait des signatures répétées, P51 étudiait la proximité spatiale. P61 examine des liens d’identité potentielle et des témoins appariés, sans en déduire une identité certaine.

## Sensibilité descriptive ajoutée après le comptage strict

Si le critère strict couvre peu de paires, examiner séparément une variante plus souple, sans consulter les remises. Même version, carburant, boîte, ville et cylindrée, km à 2 000 près, prix à 10 %, distance à 5 km, au moins 4 équipements comparables et au plus 2 différences. Une seconde variante conserve les seuils stricts mais ne requiert pas la version. Ces variantes post hoc ne sont pas des identités fiables. Les témoins suivent les mêmes règles de classes de distances et excluent les deux variantes. Le statut ferme/négociable du partenaire est apparié aussi.

Après l’absence de liens dans ces deux variantes, ajouter un écran descriptif sans version ni équipements, avec carburant, boîte, ville et cylindrée identiques selon les tolérances précédentes, km à 2 000 près, prix à 10 %, distance à 5 km. Cet écran mesure uniquement la couverture de liens possibles. Il exclut ses liens du groupe témoin.

Le contrôle à classes exactes n’a fourni aucun témoin pour cet écran. À titre exploratoire après ce constat, comparer à des véhicules de même marque, modèle, année, carburant, boîte et ville, à km connus (écart ≤ 30 000), prix à 30 % et distance ≤ 20 km. Conserver la relation vendeur, le statut de prix des deux annonces et le statut même pli / plis différents. Retenir le plus proche en distances de km, prix et géographie, avec préférence pour une annonce commune. Rapporter les écarts de distance et la couverture. Les résultats entre plis différents sont descriptifs et peuvent subir une dépendance croisée des modèles S11.

Ce témoin apparié est également vide. Présenter donc un groupe descriptif plus large de comparables, partageant marque, modèle, année, carburant et boîte, à km connus à 30 000 près et prix à 30 %, de vendeurs différents. Séparer même pli et plis différents. Ce groupe n’est pas équilibré sur la géographie, l’année étant fixée. Aucun contraste causal ni test de significativité ne sera déduit de cette comparaison.
