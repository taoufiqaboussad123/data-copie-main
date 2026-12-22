# NHXDS · Comprendre S9 en deux minutes

**15 décembre 2026 · Audit P27 · Score public communiqué de 3,01505 · 9e place · 9 soumissions**

[Rapport scientifique](RAPPORT.md) · [Trois expériences proposées](PLAN.md) · [Code des calculs](audit.py)

## Pourquoi deux scores locaux ?

Le prix à payer pour une erreur de prédiction est sa distance à la vraie remise. Si la remise réelle est de 8 % et que l'équipe prévoit 5 %, la perte est de trois points. La MAE est la moyenne de ces distances. Le meilleur choix pour cette métrique est une médiane conditionnelle, la valeur qui partage les résultats possibles en deux, compte tenu de l'annonce.

La procédure de développement P26 choisissait l'un des paramètres du modèle à chaque découpage. Elle a obtenu **3,09403**. Au moment du calcul complet, la troisième branche a produit les mêmes valeurs que S8 à la précision numérique. S9 équivaut donc à **75 % S8 et 25 % P22**. C'est ce mélange fixe qui doit servir de référence à la prochaine comparaison.

| Même découpage des 5 000 annonces | MAE locale |
|---|---:|
| S8 | 3,12259 |
| P22 seul | 3,18180 |
| **S9 fixe** | **3,09992** |

Même si P22 fait moins bien seul, ses erreurs compensent parfois celles de S8. Le mélange gagne 0,02267 point sur S8, avec cinq plis favorables. Deux plis représentent près de 80 % du gain. Ce résultat reste à confirmer.

## La découverte la plus utile

P22 calcule la probabilité qu'une annonce aboutisse à 0 ou 0,3 % de remise. S9 récupère le montant final estimé par P22. Il ne garde pas explicitement cette probabilité.

Prenons les particuliers négociables auxquels S9 prévoit entre 5 et 9 % de remise. Dans les deux groupes suivants, la prédiction de départ est du même ordre.

| Probabilité P22 de finir à 0 ou 0,3 % | Annonces | Erreur médiane de S9 |
|---|---:|---:|
| Au plus 10 % | 249 | Sous-estimation de 1,00 point |
| Plus de 25 % à 50 % | 81 | Surestimation de 2,07 points |

Les montants cachent donc une information utile à vérifier. La première expérience proposée teste si cette probabilité aide à corriger la prédiction sur des annonces jamais vues pendant l'ajustement de la correction.

![Sens des erreurs sur les 3 794 annonces négociables](gradient.svg)

## D'où viennent les grosses erreurs ?

- Les particuliers négociables représentent **54 % de l'erreur**. Améliorer les annonces ordinaires peut rapporter davantage qu'une correction très ciblée.
- Les 492 anciens négociables sans kilométrage concentrent **21 % de l'erreur**. Ils sont difficiles dans les deux sens. Augmenter systématiquement leur remise risque d'aggraver une partie des erreurs.
- Sur 940 annonces, S8 et P22 se trompent du même côté d'au moins cinq points chacun. Ces annonces portent près de **63 % de la perte**. On ne sait pas les reconnaître toutes avant de connaître la réponse.

## Que faire ensuite ?

| Ordre | Question | Budget proposé |
|---|---|---:|
| 1 | Peut-on exploiter la probabilité de faible remise dans la décision finale ? | 30–55 min |
| 2 | Les remises à 0,3 % correspondent-elles en partie à un plancher appliqué aux petits montants ? | 15–35 min |
| 3 | Le même prix indique-t-il une marge de négociation différente selon que le kilométrage est déclaré ou absent ? | 20–45 min |

Je commencerais par la première question. Le gain attendu reste modeste. Les deux autres remettent en cause la manière de représenter la négociation et sont plus incertaines.

Le score public se situe à 0,01505 point de 3,00. On ne peut pas reporter directement un gain local sur le classement. Atteindre 2,70 avec les deux branches actuelles demanderait de récupérer environ 71 % du progrès accessible à un oracle local capable de choisir les poids en connaissant chaque réponse. Cet oracle sert à mesurer la difficulté.

**Reproductibilité.** Les 3 000 montants de S9 sont intégralement reconstituables. Les modèles ajustés n'ont pas été sauvegardés. Prédire sur de nouvelles annonces nécessiterait de reconstruire la recette et de vérifier que les résultats concordent.

L'audit n'a lancé aucun entraînement. Les deux partitions réservées et les références antérieures sont intactes. Les trois expériences attendent une décision.
