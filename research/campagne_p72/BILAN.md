# P72 — Complémentarité de P55 et P48

## Résultat

Sur les cinq plis de développement 220319, la combinaison atteint
**2,976259** de MAE contre **2,990842** pour S11. Le gain de 0,014583
reste incertain après correction des comparaisons. La combinaison n’est
pas confirmée et S11 demeure la référence à 2,90427 sur Kaggle.

P55 désigne ici la règle **P54 restreinte** au segment de P55, piste
secondaire retenue dans P71. Les corrections économiques et de disponibilité
de P55 ne sont pas utilisées. P48 désigne uniquement les zones radiales.

## Comparaison appariée

| Configuration | MAE | Gain sur S11 | Plis favorables |
|---|---:|---:|---:|
| S11 | 2,990842 | — | — |
| S11 + P55 ciblé | 2,980100 | 0,010742 | 4/5 |
| S11 + P48 radial | 2,987004 | 0,003837 | 5/5 |
| S11 + les deux | 2,976259 | 0,014583 | 4/5 |

| Gain sur S11 | Pli 1 | Pli 2 | Pli 3 | Pli 4 | Pli 5 |
|---|---:|---:|---:|---:|---:|
| P55 | 0,009248 | 0,020386 | 0,015742 | −0,003557 | 0,011889 |
| P48 | 0,005081 | 0,005903 | 0,002937 | 0,002392 | 0,002874 |
| Ensemble | 0,014277 | 0,026319 | 0,019073 | −0,001237 | 0,014480 |

Intervalles bootstrap appariés par vendeur, 10 000 tirages, correction
Bonferroni sur les six comparaisons globales.

| Gain | IC simultané approximatif à 95 % |
|---|---|
| P55 sur S11 | [−0,008373 ; 0,031408] |
| P48 sur S11 | [0,001832 ; 0,005990] |
| Ensemble sur S11 | [−0,005248 ; 0,035817] |
| Ensemble sur P55 | [0,001804 ; 0,005991] |
| Ensemble sur P48 | [−0,008356 ; 0,031478] |

La sixième comparaison et les intervalles descriptifs par segment sont
dans [results.json](results.json).

## Segments

| Segment | n | S11 | P55 | P48 | Ensemble |
|---|---:|---:|---:|---:|---:|
| Anciens négociables sans km | 492 | 6,355956 | 6,246793 | 6,352192 | 6,242990 |
| Autres négociables | 3 302 | 2,850204 | 2,850204 | 2,844955 | 2,844955 |
| Prix fermes | 1 206 | 2,003070 | 2,003070 | 2,003070 | 2,003070 |
| Particuliers | 2 957 | 3,343102 | 3,325616 | 3,336638 | 3,319194 |
| Professionnels | 2 043 | 2,480986 | 2,480007 | 2,480952 | 2,479901 |

Les trois premières lignes forment une partition. Les contributions au gain
global s’obtiennent en multipliant le gain du segment par n/5 000.
Pour l’ensemble, les anciens négociables sans km contribuent environ
0,011116 point de gain, les autres négociables 0,003466, les prix fermes zéro.
Les résultats par vendeur et kilométrage se recoupent.

## Complémentarité

P55 modifie 462 prédictions, P48 en modifie 3 537. Les deux modifient
461 annonces, avec des signes opposés pour 184 d’entre elles. La corrélation
des deltas est 0,134 sur toutes les annonces, 0,359 sur le recouvrement.
Les résidus P55/P48 restent très corrélés, à 0,995 environ.
Le gain combiné dépasse la somme des gains isolés de seulement
0,000004 point. Les gains sont donc presque additifs sur ces prédictions,
sans interaction importante démontrée.

## Séparation et limites

Les identifiants, l’ordre, les plis et les prédictions S11 concordent dans
les archives P45/P48/P54/P55. P55 ciblé correspond exactement à P54 sur
le segment et à S11 ailleurs. P48 calcule ses centres et moyennes sur le
train externe. P54 utilise les voisins du train externe. Les réponses du
pli évalué ne servent pas à construire ces corrections.

La combinaison additionne les deux différences archivées à S11 et borne
le résultat à [0,100]. Les deltas individuels sont déjà bornés. Aucun poids
ni paramètre n’a été ajusté. Les vérifications de provenance reposent sur
les scripts et archives historiques, sans réentraînement de S11.

Les plis ont déjà servi à choisir les pistes. La sélection du segment P55
après exploration de P54 crée un risque d’optimisme que le bootstrap ne
couvre pas. Les intervalles conditionnent sur les prédictions et ne
constituent pas une confirmation indépendante. Aucun résultat Kaggle de
la combinaison n’est connu.

## Archives

[Protocole](PROTOCOLE.md) · [Code](analyse.py) ·
[Résultats détaillés](results.json) · [Prédictions](oof_combined.npz).
Aucun entraînement, aucune soumission ni opération Git. S11 et les
partitions de confirmation sont préservés.
