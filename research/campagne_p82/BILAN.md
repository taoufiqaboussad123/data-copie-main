# P82 — Cohérence de S11 avec les masses à 0 et 0,3 %

## Décision

S11 reste la référence à **2,90427** sur Kaggle et **2,99084** en
développement. L'audit ne démontre aucun gain d'une nouvelle décision
probabiliste. Les probabilités P22 partagé sont disponibles sur les cinq
plis, mais S11 ne fournit pas une distribution conditionnelle complète.
Une reconstruction après géographie demanderait une hypothèse explicite
sur la manière de modifier les masses et la queue, puis une validation imbriquée.

## Méthode

Train officiel, cinq plis 220319. Les indices P22 et identifiants P45 sont
alignés. La parité S9 = 0,75 S8 + 0,25 P22 partagé est vérifiée.
Les zones sont fixées à [0 ; 0,15], ]0,15 ; 0,45] et ]0,45 ; 100].
Les voisinages serrés sont à ±0,05 point de 0 ou de 0,3. Les cibles
interviennent seulement dans les scores et les fréquences descriptives.
L'arrondi au dixième est présenté à titre de contrôle illustratif, sans
sélection de seuil.

Le train compte 1 787 zéros et 542 valeurs à 0,3 %, sans valeur strictement
entre les deux. Pour P22 partagé, p0 = P(Y=0|X), pm = P(Y≤0,3|Y>0,X),
p3 = (1−p0) pm et L = p0+p3. Cette interprétation repose sur le support
observé. La règle de médiane P22 basée sur p0 et L est vérifiée sur les
5 000 sorties archivées, sans réentraînement.

## Effet des étapes

Sur les 3 794 annonces négociables :

| Méthode | MAE | Prédictions exactement 0 | Exactement 0,3 | À ±0,05 de 0 | À ±0,05 de 0,3 |
|---|---:|---:|---:|---:|---:|
| S8 | 3,47619 | 103 | 0 | 217 | 93 |
| P22 partagé | 3,55964 | 547 | 449 | 547 | 449 |
| S9 | 3,44858 | 77 | 0 | 176 | 67 |
| S11 | 3,30482 | 351 | 0 | 370 | 50 |

Sur les 5 000 lignes, les MAE S8 / S9 / S11 valent 3,12259 / 3,09992 /
2,99084. Le mélange des prédictions ponctuelles réduit le nombre de valeurs
proches des atomes dans la zone serrée. La correction géographique change
encore la décision et le bornage crée des zéros. Dans les trois zones larges,
175 annonces négociables changent de zone de S8 à S9, puis 503 de S9 à S11.
Ces déplacements ne sont pas des changements de probabilités.

Parmi les 370 négociables S11 à ±0,05 de zéro, 181 ont réellement une remise
nulle et 140 une remise de 0,3. Parmi les 50 à ±0,05 de 0,3, 18 sont nuls et
17 valent 0,3. Ces effectifs montrent que proximité de la prédiction et
probabilité d'un atome ne sont pas interchangeables.

Arrondir S11 au dixième crée 53 prédictions à 0,3 sur le train complet,
contre zéro avant arrondi. La MAE globale passe de 2,99084 à 2,99118.
Cet arrondi ne reconstruit aucune probabilité.

## Probabilités archivées

| Événement P22 partagé | Moyenne prévue | Fréquence observée | Brier |
|---|---:|---:|---:|
| Y=0 | 0,35553 | 0,35740 | 0,11533 |
| Y=0,3 | 0,10290 | 0,10840 | 0,07647 |
| Y≤0,3 | 0,45844 | 0,46580 | 0,13928 |

Ces moyennes concernent les 5 000 lignes. Dans la zone S11 ]0,15 ; 0,45],
la probabilité P22 de 0,3 est 0,22863 en moyenne contre 0,30872 observé
sur 149 lignes. Il s'agit de la probabilité **P22** évaluée sur une sélection
par S11. Ce n'est pas une probabilité issue de S11. Les tranches de calibration
et résultats par population figurent dans [calibration.csv](calibration.csv)
et [results.json](results.json).

Les cinq archives P22 contiennent p0 et pm, ainsi que la médiane, mais pas
les neuf quantiles de queue. Le seul pli complet de P28 contient aussi ces
quantiles bruts et calibrés. Pour son pli 1, les p0 et pm bruts concordent
exactement avec P22, les 1 000 séries de neuf quantiles sont monotones et
bornées, et les médianes concordent à 7,11 × 10⁻¹⁵ près. Cela ne fournit pas
la queue des quatre autres plis.

## Reconstruction envisageable

Si une loi complète fournit p0*, p3* et une CDF de queue H*, sa médiane est
0 si p0*≥0,5, 0,3 si p0*<0,5≤p0*+p3*, sinon le quantile de H* au rang
(0,5−p0*−p3*)/(1−p0*−p3*). Les masses doivent être positives et leur somme
au plus égale à 1, et H* monotone.

S9 moyenne des **prédictions ponctuelles**. S8 ne fournit pas de CDF
archivée. Assimiler S8 à une masse de 75 % rendrait la médiane du mélange
de lois égale à S8, ce qui ne reproduit pas S9. S11 ajoute une correction
géographique à S9 puis borne la valeur. Décaler toute la loi déplace aussi
l'atome 0,3 et peut créer une masse à zéro après bornage. Cette transformation
est possible mathématiquement mais ne reproduit pas les masses de S11 et
n'est pas calibrée. Une autre hypothèse repondérerait les masses et la queue
conditionnellement à la géographie. Il faudrait spécifier cette loi, disposer
des quantiles hors pli dans chaque sous-apprentissage et valider les décisions
sur des plis externes intacts. Aucun candidat de ce type n'a été entraîné.

## Historique et nouveauté

- [P14](../campagne_p14/BILAN.md) utilisait des masses séparées et des lois
  de queue à un ou deux régimes. Ses candidats perdaient face à P12.
- [P22](../campagne_p22/BILAN.md) construit déjà la médiane complète avec
  deux probabilités et des quantiles. P82 ne réentraîne pas P22.
- [P27](../campagne_p27_audit_astra/RAPPORT.md) audite les masses et la
  formulation probabiliste. [P28](../campagne_p28/BILAN.md) calibre les
  probabilités et quantiles et intègre L, sur un seul pli complet. Son
  meilleur résultat corrigé, 3,27427 contre 3,28718, reste exploratoire.
- [P29](../campagne_p29/BILAN.md) compare censure, masse séparée et loi
  tronquée. La masse séparée gagne 0,00529 point en mélange sur les plis
  déjà utilisés, sans confirmation robuste.
- [P60](../campagne_p60/CLOTURE.md) n'a pas évalué le snapping. Les sorties
  internes S11 et probabilités nécessaires pour sélectionner les seuils dans
  les plis internes, aléatoires et groupés vendeur, manquaient. Les OOF
  externes P22 ne remplacent pas cette imbrication.
- [P69](../campagne_p69/BILAN.md) testait des champs spatiaux probabilistes
  conjoints. Le pilote partagé perd 0,49394 point face à S11 sur un pli.
  Le contrôle de permutation n'a pas été réalisé.

La question encore distincte est la cohérence d'une distribution après
intégration géographique. Elle n'est pas validée par les probabilités P22
seules. Une simple discrétisation ou un retour à P22 répéterait les travaux
antérieurs. Aucun entraînement, aucune soumission ni opération Git.

## Reproduction

[Protocole](PROTOCOLE.md) · [Script](diagnostic.py) ·
[Résultats](results.json) · [Zones](zones.csv) ·
[Transitions](transitions.csv) · [Calibration](calibration.csv).
Depuis la racine, exécuter `.venv-windows\\Scripts\\python.exe -B -X utf8 research/campagne_p82/diagnostic.py`.
Seules les OOF de développement sont utilisées. S11 et les partitions de
confirmation sont préservés.
