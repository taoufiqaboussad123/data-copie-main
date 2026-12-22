# P65 — Audit des données et de la cible

## Périmètre et définition officielle

Le README du kit indique « You predict the discount the buyer obtained, in percent of the asking price ». La métrique est la MAE. La page du concours et le règlement complet sont seulement référencés dans le README, sans copie locale intégrale consultée. Aucun accès Internet. La cible `discount` est donc la remise obtenue par l’acheteur, en pourcentage du prix affiché. Le README local ne décrit pas le processus de négociation ni une règle d’arrondi.

`decote_net` est une construction auxiliaire de notre pipeline. Sa cible Ridge est `log(P × (1 − discount/100))`, avec le prix normalisé. Ce prix net reconstruit n’est pas une colonne observée ni une mesure indépendante de la valeur intrinsèque. Le modèle final prédit toujours `discount`.

## Inventaire

Le train contient 5 000 lignes et 51 colonnes. Le test contient 3 000 lignes et 50 colonnes, sans `discount`. `n_messages` existe dans les deux fichiers mais est manquant sur 100 % du test. [Dictionnaire complet](dictionnaire_s11.csv) donne pour chaque colonne les types pandas, les taux de manque, les nombres de valeurs distinctes hors valeurs manquantes, le rôle dans S11 et la justification. [Statistiques brutes](columns.csv) disponibles séparément.

Les absences les plus fréquentes concernent `version` (33,36 % train, 34,93 % test), `service_history` (34,36 %, 35,53 %) et `km` (16,32 %, 15,40 %). Les statistiques test portent uniquement sur ses variables disponibles.

## Erreurs hors pli

Les prédictions `adaptive` de P45 sont alignées sur les identifiants du train. Elles reproduisent une MAE de 2,9908415624 sur les cinq plis de développement 220319. Le résidu est la cible moins la prédiction. Les [50 erreurs absolues les plus élevées](top50_train.csv) représentent 8,40 % de la somme des erreurs, soit 0,25121 point de MAE. Leur erreur moyenne vaut 25,12149 points. Parmi elles, 49 sont des sous-prédictions, 33 concernent un prix ferme et 26 un kilométrage absent. Les catégories se recoupent. La sélection des plus grandes erreurs ne mesure pas leur prévisibilité.

| Segment exclusif | Effectif | MAE | Contribution MAE | Part de l’erreur | Top 50 |
|---|---:|---:|---:|---:|---:|
| Prix ferme | 1 206 | 2,00307 | 0,48314 | 16,15 % | 33 |
| Négociable, ancien, km absent | 492 | 6,35596 | 0,62543 | 20,91 % | 12 |
| Négociable, ancien, km présent | 950 | 3,92351 | 0,74547 | 24,92 % | 3 |
| Négociable, récent, km absent | 142 | 4,36789 | 0,12405 | 4,15 % | 1 |
| Négociable, récent, km présent | 2 210 | 2,29131 | 1,01276 | 33,86 % | 1 |

Ancien signifie année d’immatriculation ≤ 2011 dans ce diagnostic. La contribution est la somme des erreurs absolues du segment divisée par 5 000. Chaque famille de [segments](segments.csv) se somme séparément à la MAE globale. Les familles se chevauchent entre elles.

## Constats et limites

Sur les 1 206 annonces marquées `price_firm=1`, 1 015 ont une remise nulle et 191 une remise positive, dont 181 au-dessus de 0,3 %. La médiane des remises positives de ce groupe vaut 11,5 %. S8 impose zéro à cette branche, tandis que le mélange S9 inclut P22 partagé et peut être positif. La correction géographique de S11 ne change pas les prix fermes. Ce constat décrit une association, sans établir pourquoi les annonces marquées fermes ont une remise.

Les 3 332 versions renseignées se répartissent en 2 971 chaînes distinctes, aucune avec plus de cinq occurrences. Le one-hot HGB de seuil 10 regroupe donc toutes les versions renseignées rares. LightGBM utilise aussi des catégories natives. P34, P38, P40 et P50 ont déjà étudié les informations techniques ou textuelles de version. P50 n’a pas montré de gain global avec l’intégration testée. Les fragments ne constituent pas une piste neuve à eux seuls.

Les champs temporels restent numériques bruts dans S11, et les options sont utilisées comme indicateurs individuels. Les interactions temporelles et d’équipements ont fait l’objet de travaux antérieurs, notamment P48–P50 et les premières campagnes de variables. Les longueurs sont disponibles, le texte intégral des descriptions et les images ne figurent pas dans les colonnes. L’association géographique est déjà exploitée par P45. Les informations peu exploitées dans une branche peuvent être utilisées dans une autre. Aucun gain supplémentaire n’est établi par cet audit.

## Traçabilité historique

[Index des archives P0–P64](index_historique.json) recense les bilans et protocoles locaux disponibles par numéro. Il ne prouve pas l’exécution d’une configuration quand son dossier est absent. Les bilans ciblés P34/P38/P40/P50, P53–P55, P57/P58/P60 et P61–P64 ont été examinés pour les interprétations pertinentes. P60 n’a pas évalué le snapping. P61/P62 n’ont pas établi de signal robuste. P64 a testé la diversification sur un seul pli.

## Reproduction

Depuis la racine, exécuter `python -B research/campagne_p65/audit.py`, puis `roles.py` et `archive.py` dans ce même dossier. Les scripts ne font aucun ajustement. Aucune partition de confirmation, aucune cible test, aucune soumission ni opération Git. Les références S11 restent intactes.
