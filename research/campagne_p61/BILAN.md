# P61 · correspondances de véhicules

## Décision

**Diagnostic terminé, aucun candidat retenu.** Aucun lien ne satisfait le critère strict préenregistré. Une recherche exploratoire plus large trouve 11 paires proches, sans preuve d’identité physique. S11 reste la référence. Les liens ne sont pas des probabilités d’identité calibrées, faute d’identifiants physiques vérifiés.

## Couverture

Sur 5 000 annonces du train officiel, 7 230 paires partagent marque, modèle et année. Parmi elles, 136 partagent une version normalisée renseignée et 15 satisfont simultanément version, carburant, boîte, ville et cylindrée. Une seule satisfait aussi le seuil de prix de 3 %. Aucune ne satisfait en plus la distance de 1 km. Le critère strict complet, incluant km et équipements, donne **0 paire**. Le critère sans version mais avec les autres contraintes strictes donne également 0.

Les règles assouplies ont été ajoutées après le comptage, avant examen des remises de ces paires. La variante gardant la version donne 0. Sans version ni équipements, avec km à 2 000 près, prix à 10 %, distance à 5 km, et même carburant, boîte, ville et cylindrée, on obtient **11 paires, 22 annonces, 22 vendeurs distincts**. Ces paires sont des candidates faibles. Les seuils peuvent aussi manquer de vraies répétitions dont le prix, le lieu ou les données ont changé.

## Remises et résidus

| Groupe descriptif | Paires | Écart absolu moyen des remises | Écart absolu moyen des résidus S11 |
|---|---:|---:|---:|
| Proches, règles assouplies | 11 | 2,2455 | 0,9724 |
| Comparables techniques, autre vendeur | 1 613 | 4,2296 | 2,8566 |

Le groupe comparable partage marque, modèle, année, carburant, boîte et cylindrée, avec km à 30 000 près et prix à 30 %. Les groupes diffèrent en proximité géographique et économique. Les 11 paires ne disposent d’aucun témoin apparié selon les règles prévues. Ces moyennes sont pondérées par paire, avec des annonces parfois répétées chez les comparables.

Une seule des 11 paires proches appartient au même pli S11. Pour cette paire, les écarts de remise et de résidu valent 0,30 et 0,0030 point. Une seule paire ne permet aucune estimation de corrélation. Les dix autres paires traversent les plis. Un modèle S11 ayant prédit une extrémité peut avoir appris la cible de l’autre. Le contraste global ci-dessus est donc descriptif et ne valide aucun gain prédictif. Aucun intervalle fiable de contraste apparié n’a été calculé.

## Historique et limites

P5 comptait 5 000 signatures complètes uniques et quatre lignes dans deux groupes de signature vendeur–véhicule–année–prix. P18 apprenait des différences entre véhicules comparables de vendeurs différents, jusqu’à 30 000 km d’écart. P51 examinait la corrélation spatiale de résidus. P61 cherche des répétitions possibles d’un même objet. Une proximité de caractéristiques ne suffit pas à établir cette identité.

## Validation envisageable

Construire les liens sans remise ni résidu. Regrouper les annonces liées par composantes connexes, puis placer chaque composante entière dans un seul pli externe et interne. Comparer à une validation aléatoire et, si nécessaire, à un regroupement vendeur. Vérifier la taille des composantes et la sensibilité aux faux liens. Si une méthode exploite des étiquettes de voisins, n’utiliser que celles du train du pli et exclure les liens de validation. La validation groupée mesure la généralisation à de nouveaux véhicules.

## Reproduction

[Protocole](PROTOCOLE.md) · [Code](diagnostic.py) · [Résultats agrégés](results.json). Exécuter `python -B research/campagne_p61/diagnostic.py` depuis la racine. Le script vérifie l’empreinte du train et l’alignement des identifiants S11. Temps du calcul principal inférieur à une seconde. Aucun entraînement, accès au test, usage des partitions de confirmation, soumission ou opération Git.
