# P37 · Retour à la simplicité

## Décision

**Conserver S9.** La comparaison donne 3,09992 pour S9, 3,65401 pour A, 3,61496 pour B et 3,48912 pour C. Le prix relatif améliore la régression linéaire de 0,03905 point sur cinq plis sur cinq. Le noyau RBF gagne 0,12585 point sur B, également sur cinq plis. Aucune des trois solutions indépendantes ne dépasse S9 sur un pli.

## Protocole

Le [plan](PLAN.md) propose huit champs et un centrage simple des prix. La [grille préenregistrée](PROTOCOLE_EXECUTION.md) adapte les paramètres fixes du plan à la demande de sélection interne. Les cinq plis externes sont ceux de la graine 220319. Les trois plis internes, communs aux configurations, servent uniquement à choisir C et gamma. Les scores externes ne servent pas à régler ces paramètres.

Les cinq mesures numériques sont l'année, le log du prix corrigé, les kilomètres, la cylindrée corrigée et les photos. Elles décrivent l'usage, la gamme et l'annonce. Les trois catégories sont le type de vendeur, la ville et l'entretien. Elles décrivent le contexte de négociation. Un indicateur distingue km absent et km nul. Les prix sous 1 000 sont multipliés par 1 000, les cylindrées au-dessus de 10 divisées par 1 000. Les catégories sont nettoyées des espaces superflus.

Sur les négociables du train courant, imputation médiane puis standardisation des mesures numériques. Encodage binaire des catégories, modalité explicite pour l'absence, bloc nul pour les inconnues. L'indicateur de km absent reste binaire. A utilise ces champs. B ajoute Z. C utilise les mêmes entrées que B avec un noyau RBF exact.

Pour Z, on centre log(prix) par la médiane de l'année, avec les années ≤ 2002 regroupées. On soustrait ensuite la médiane de cet écart pour la marque et le modèle si au moins cinq références existent. Sinon on conserve le premier écart. Une année inconnue utilise la médiane globale. Les références incluent les fermes et proviennent uniquement du train courant. Les lignes du train reçoivent des références calculées hors de leur bloc historique, y compris dans la sélection interne. La validation utilise les références du train correspondant. Aucun prix auxiliaire appris.

Les SVR utilisent epsilon 0, tolérance 0,001 et au plus 100 000 itérations. Les sorties sont bornées à [0,100] et fixées à zéro sur les fermes. S9 conserve ses prédictions historiques. Aucun mélange ni correcteur. Les messages et leurs dérivés sont exclus dès la lecture des données de travail.

## Résultats globaux et par pli

| Modèle | Global | Pli 1 | Pli 2 | Pli 3 | Pli 4 | Pli 5 |
|---|---:|---:|---:|---:|---:|---:|
| S9 | 3,09992 | 3,28718 | 3,09799 | 3,00843 | 2,94090 | 3,16510 |
| A | 3,65401 | 3,76988 | 3,67123 | 3,63193 | 3,41635 | 3,78066 |
| B | 3,61496 | 3,73794 | 3,62106 | 3,59409 | 3,38928 | 3,73244 |
| C | 3,48912 | 3,61062 | 3,50188 | 3,43549 | 3,29538 | 3,60221 |

Le gain est la MAE du témoin moins celle du candidat. Les contrastes utilisent les mêmes annonces. Les intervalles bilatéraux corrigés à 95 % proviennent de 5 000 tirages appariés par vendeur, avec correction de Bonferroni sur cinq contrastes. La borne unilatérale préenregistrée figure dans le JSON.

| Contraste | Gain | IC corrigé bilatéral | Plis favorables |
|---|---:|---:|---:|
| B contre A | +0,03905 | [+0,01984 ; +0,06057] | 5/5 |
| C contre B | +0,12585 | [+0,07452 ; +0,17642] | 5/5 |
| A contre S9 | −0,55409 | [−0,64327 ; −0,47044] | 0/5 |
| B contre S9 | −0,51504 | [−0,60361 ; −0,43502] | 0/5 |
| C contre S9 | −0,38920 | [−0,46502 ; −0,31925] | 0/5 |

Les gains de B sur A par pli sont +0,03194, +0,05017, +0,03784, +0,02708 et +0,04822. Ceux de C sur B sont +0,12732, +0,11919, +0,15859, +0,09390 et +0,13023. Ces différences comparent des procédures dont C est sélectionné séparément dans chaque train externe.

## Segments

| Segment | n | S9 | A | B | C |
|---|---:|---:|---:|---:|---:|
| Prix fermes | 1 206 | 2,00307 | 2,01020 | 2,01020 | 2,01020 |
| Négociables | 3 794 | 3,44858 | 4,17653 | 4,12507 | 3,95922 |
| Professionnels négociables | 1 435 | 3,29786 | 4,01674 | 3,96906 | 3,79291 |
| Particuliers négociables | 2 359 | 3,54026 | 4,27373 | 4,21997 | 4,06039 |
| Négociables sans km | 634 | 6,08667 | 6,79574 | 6,78221 | 6,45003 |
| Négociables avec km | 3 160 | 2,91929 | 3,65103 | 3,59196 | 3,45948 |
| Anciens négociables sans km | 492 | 6,53854 | 7,31947 | 7,27505 | 6,95727 |
| Négociables avec repli marque–modèle | 571 | 3,87191 | 4,43345 | 4,44205 | 4,25261 |

La règle zéro sur les fermes, imposée par le plan P37, coûte environ 0,00172 point global de plus que les sorties historiques de S9. Elle ne peut expliquer l'écart total. Les détails, dont les médianes des résidus, sont dans [segments.csv](segments.csv).

## Convergence et coût

Les 180 ajustements internes et les 15 ajustements externes ont convergé. Le maximum observé en interne est de 61 156 itérations. Les C retenus sont 3 pour A sur les cinq plis, 3, 3, 3, 1, 3 pour B et 3 pour C. Les multiplicateurs gamma de C sont 1, 0,5, 0,5, 1, 0,5. La borne haute de la grille est souvent retenue. La grille reste inchangée pour cette campagne.

Le pilote réutilisé a pris 3,55 s. L'exécution complète a pris 59,37 s, pilote compris. Les appels d'ajustement et de prédiction totalisent environ 11,69 s pour A, 11,83 s pour B et 34,21 s pour C, y compris la sélection interne. Le coût total reste inférieur à 15 minutes.

## Interprétation et limites

Z apporte un signal utile à la régression linéaire. La relation non linéaire améliore encore cette famille réduite. La comparaison à S9 change simultanément les variables et la famille de modèles. Elle ne permet pas d'isoler la contribution des auxiliaires historiques. Les plis de développement ont déjà servi à de nombreuses décisions. Les intervalles conditionnent sur les prédictions obtenues et ne constituent pas une confirmation indépendante.

[Résultats complets](results.json) · [OOF alignées](oof_aligned.npz) · [Paramètres et scores internes du pli 1](fold_1_info.json) · [Code](run.py) · [Analyse](analyze.py).

Les partitions 8173 et 9029 restent réservées. S9 et ses fichiers restent intacts. Aucune soumission, opération Git ou expérience supplémentaire.
