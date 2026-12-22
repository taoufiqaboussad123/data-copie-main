# P69 — Bilan du pilote spatial conjoint

## Décision

**Ne pas étendre aux cinq plis.** Sur le premier pli externe de développement
220319, A2 obtient 3,70370 contre 3,20976 pour S11. Le gain est de
−0,49394 point. Le partage spatial ne bat ni A1 ni les champs distincts.
Le filtre préenregistré échoue. Les quatre autres plis et le test par blocs
géographiques n’ont pas été lancés. Aucune soumission n’est recommandée.

| Variante | MAE du pli 1 | Gain contre S11 |
|---|---:|---:|
| S11 | 3,20976 | — |
| A0, sans champ | 3,77530 | −0,56554 |
| A1, champ sur 0,3 seulement | 3,65340 | −0,44364 |
| Asep, deux champs distincts | 3,53260 | −0,32284 |
| A2, champ partagé | 3,70370 | −0,49394 |

Les 1 000 lignes du pli sont communes. Les prix fermes sont prédits à zéro
dans les quatre variantes, comme prévu par P68. S11 peut y prédire une valeur
positive. Sur les 247 prix fermes du pli, MAE 2,38745 contre 2,33722 pour S11.

## Méthode et contrôles

Le modèle apprend trois réponses sur les négociables, avec une probabilité
de zéro, une probabilité conditionnelle de 0,3 et une loi normale tronquée
pour log(Y−0,3) au-delà de 0,3. Les intervalles d’arrondi entrent dans la
vraisemblance. La médiane est obtenue en inversant la CDF complète sur la
grille des valeurs possibles. A2 partage le champ entre les deux dernières
composantes, avec coefficient −λ sur la moyenne de la queue. λ estimé sur
le train du pli vaut 3,37794. Les effets fixes et le champ sont régularisés.

Le champ utilise une base Matérn 3/2 de rang réduit, centrée par ville.
L’incertitude conditionnelle du champ est approchée par Laplace et intégrée
par quadrature à neuf points. L’incertitude des coefficients non spatiaux
n’est pas intégrée. Les références, encodages, centrages, nœuds et champs sont
construits sur le seul train externe. Les sorties S11 servent uniquement de témoin.

Le premier pilote technique a atteint la limite de 500 itérations pour Asep.
Après amendement du solveur, les quatre optimisations ont terminé par le
critère de réduction relative de l’objectif. Les normes de gradient finales
sur le train externe sont de 0,117 à 0,157. Ce critère n’établit pas un optimum
global. Les contrôles directionnels initiaux passent. Une reproduction du
pli vérifie des prédictions identiques et des violations nulles de monotonie
et de l’inégalité de médiane, à la précision numérique près. L’erreur maximale
de normalisation vaut 2,22 × 10⁻¹⁶.

## Résultats par segment

| Segment | n | S11 | A0 | A1 | Asep | A2 |
|---|---:|---:|---:|---:|---:|---:|
| Anciens, année ≤ 2011 | 404 | 4,43847 | 5,30421 | 5,17624 | 4,97351 | 5,13663 |
| Km absent | 163 | 6,05796 | 6,86442 | 6,80123 | 6,57669 | 6,84233 |
| Particuliers | 599 | 3,53564 | 4,14407 | 3,99349 | 3,88648 | 4,14023 |
| Anciens négociables sans km | 96 | 7,02434 | 8,08646 | 7,99375 | 7,48646 | 7,54167 |

Sur les négociables, Brier du zéro proche de 0,11738 pour les quatre variantes.
Pour la concession de 0,3 conditionnellement à une remise positive, Brier
de 0,09395 pour A1, 0,09395 pour Asep et 0,11397 pour A2. La couverture
empirique de la médiane A2 va de 0,4303 en strict à 0,5352 en inclusif,
ce qui tient compte des masses ponctuelles. Cela ne suffit pas à garantir
une bonne calibration conditionnelle.

Le gain A2 contre S11 reste négatif après retrait successif de chaque ville
de l’évaluation. L’intervalle descriptif par blocs de 0,05° est
[−0,69347 ; −0,32204]. Il conditionne sur ce pli et ces prédictions, sans
réentraînement ni correction de multiplicité. Il ne mesure pas l’incertitude
entre plis. Les densités et les erreurs signées sont détaillées dans l’archive.

## Coût et archives

CPU limité à 11 processeurs logiques accessibles, calcul numérique à un fil.
Le second passage a pris 9,68 s, la reproduction de contrôle 10,58 s.
Le premier passage interrompu est conservé séparément. Le budget de 40 min
n’a pas été dépassé. Aucun modèle préentraîné, aucune donnée externe,
aucune confirmation, aucune copule, soumission ou opération Git.

[Protocole et amendement](PROTOCOLE.md) · [Pli 1](v2/fold_1.npz) ·
[Contrôles numériques](v2/numerical_checks.json) · [Analyse](v2/analysis.json) ·
[Ajustements](v2/fold_1_fit.json) · [Critère d’arrêt](v2/gate.json) ·
[Échec initial](error.json).

Le résultat réfute l’intérêt du partage dans ce pilote et cette formulation.
Il ne démontre pas l’absence de toute dépendance spatiale ni une limite théorique
de la MAE. Attendre une nouvelle autorisation avant toute autre expérience.
