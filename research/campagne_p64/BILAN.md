# P64 — bilan du pilote multi-graines

## Décision

Conserver S11. La moyenne et la médiane des trois variantes ne battent pas le
témoin sur ce pli. Ne pas engager de confirmation complète à ce stade. Ce test
sur un seul pli ne permet pas de conclure sur l'ensemble des partitions.

## Sensibilité et protocole

P20-D diversifiait les partitions de S5 et P20-B celles du correcteur seul.
La diversification de l'ensemble de S11, incluant S8 et P22, constitue une
comparaison distincte. Les partitions des auxiliaires Ridge et de prix, celles
du correcteur, les graines des estimateurs et les têtes P22 peuvent dépendre
des graines. L'effet exact dépend de l'algorithme. La règle géographique P45
est déterministe à prédictions et données fixées.

Le premier pli externe de développement de la graine 220319 contient 1 000
annonces, issues de 699 vendeurs. Les trois décalages ont été fixés avant le
calcul. La parité du témoin historique avec P45 est exacte, écart maximal 0.
La correction géographique et les poids historiques restent fixes. Les trois
variantes changent les graines internes, tout en conservant le même train et
la même validation. Durée totale 588,1 s, dont 148,3 s pour la parité et
143,4 / 147,4 / 148,9 s pour les variantes.

## Résultats

| Configuration | MAE | Gain contre S11 | IC 95 % du gain par vendeur |
|---|---:|---:|---|
| S11 historique | 3,20976 | 0 | — |
| Graine 1 | 3,23091 | −0,02115 | [−0,06089 ; 0,01977] |
| Graine 2 | 3,22275 | −0,01299 | [−0,05416 ; 0,02806] |
| Graine 3 | 3,21780 | −0,00805 | [−0,04626 ; 0,03191] |
| Moyenne | 3,21665 | −0,00689 | [−0,04062 ; 0,02768] |
| Médiane | 3,21849 | −0,00873 | [−0,04377 ; 0,02735] |

Les intervalles sont descriptifs, appariés, avec 5 000 rééchantillonnages par
vendeur. Les résidus des variantes ont des corrélations de 0,99314 à 0,99463.
Leurs écarts absolus moyens de prédiction sont de 0,36054 à 0,39931 point.
La dispersion existe donc, mais les erreurs restent très semblables. La moyenne
atténue une partie de la variation sans dépasser le témoin. Aucune conclusion
sur un gain généralisable ou sur le score Kaggle n'est établie.

## Traçabilité

[Protocole](PROTOCOLE.md), [entraînement](run.py), [analyse](analyse.py),
[mesures et matrices](results.json). Les quatre fichiers `seed_*.npz`
contiennent les indices et prédictions du pli. Aucun entraînement de P63-B,
aucune soumission ni opération Git. Les références et partitions réservées
restent intactes.
