# P78 — Complément diagnostique après P79

Diagnostic sans entraînement, sur le train officiel et les OOF S11/P45.
P79 a déjà exécuté le pilote de concurrence locale. Aucune de ses recettes
n'est réentraînée. Les confirmations, le test et les messages restent exclus.

## Piste 1

Examiner les bilans P47, P76, P77 et P79. Distinguer la proximité de prix
utilisée pour sélectionner les voisins, le rang du prix et l'excès local
d'offres moins chères. P79 constitue déjà un test partiel de ces interactions.
Ne pas répéter ce pilote. Le stock réellement disponible et les intentions
de fixation du prix ne sont pas observés.

## Piste 2

Sur les négociables de 2011 ou avant sans km, décrire les distributions de
remise et résidus par marque, modèle, âge, prix absolu, écart A, ville et type
de vendeur. Examiner aussi âge × A, marque × vendeur, ville × vendeur et
modèle × A. Les catégories fréquentes sont définies par effectif, sans cible.
Rapporter les effectifs, quantiles, masses et contrastes par pli si chaque
groupe est suffisamment fourni. Aucun choix de modèle sur ces résultats.

## Piste 3 prioritaire

Former des paires de vendeurs distincts, sans remise ni résidu dans les
critères. Les niveaux sont emboîtés

- L0 : marque, modèle, carburant et boîte identiques, année à ±2 ans.
- L1 : L0, année à ±1, carrosserie identique, cylindrée à 20 % près,
  même disponibilité du km et écart ≤30 000 km si connu.
- L2 : L1, année identique, version renseignée identique, même ville,
  prix à 15 % près, km à 10 000 près si connu.
- L3 : L2, prix à 5 % près, distance ≤1 km, km à 2 000 près,
  cylindrée à 5 % près, au moins 8 équipements comparables et au plus
  une différence.

Les ratios de prix et de cylindrée utilisent le rapport max/min. Les deux km
absents sont compatibles à L1–L3, avec résultats séparés. Les paires du même
pli sont le diagnostic principal des résidus, puisque leurs deux cibles sont
absentes de l'apprentissage ayant produit S11. Les paires de tous les plis
sont dénombrées séparément, et leurs remises décrites sans utiliser les
résidus pour conclure. Rapporter différences absolues, décomposition des
différences quadratiques, effectifs uniques, pondération équilibrée par
annonce et sensibilité en retirant chaque pli. Les paires ne sont pas
indépendantes. Un bootstrap par composantes de vendeurs reliés n'est fourni
que si au moins dix composantes existent et aucune ne dépasse 25 % des paires.
Les dispersions ne démontrent ni erreur irréductible ni gain récupérable.
