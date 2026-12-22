# P66 — Exceptions aux prix fermes

## Décision

Ne pas lancer la phase 2. Le filtre [préenregistré](PROTOCOLE.md) ne passe pas.
La fréquence de remises positives varie selon les profils, mais aucun groupe
prédéfini suffisamment représenté ne dépasse 50 % de positives. Le témoin
zéro ne bat pas S11. Ce constat ne prouve pas qu’aucun signal individuel
n’existe. P2 avait déjà testé une probabilité spécifique aux prix fermes puis
un quantile conditionnel sur les remises positives.

## Diagnostic

Sur 1 206 prix fermes, 191 ont une remise positive (15,84 %) et 1 015 une
remise nulle. Parmi les positives, médiane 11,5 %, quartiles 6,9 et 17,65 %,
90e percentile 25,4 %, maximum 39,2 %. Les quantiles concernent uniquement
les 191 positives.

| Profil | Positives / total | Fréquence |
|---|---:|---:|
| Professionnels | 29 / 608 | 4,77 % |
| Particuliers | 162 / 598 | 27,09 % |
| Km absent | 44 / 182 | 24,18 % |
| Km présent | 147 / 1 024 | 14,36 % |
| Particulier, ancien, km absent | 29 / 77 | 37,66 % |
| Prix relatif bas | 56 / 441 | 12,70 % |
| Prix relatif haut | 87 / 454 | 19,16 % |

Les [groupes](groupes.csv) comprennent les villes, leurs croisements avec
le vendeur et les interactions prédéfinies. Les [résumés numériques](numeriques.csv)
décrivent les distributions des deux groupes. Les différences peuvent refléter
la composition des annonces et ne démontrent aucune causalité. Le prix relatif
est calculé contre les annonces du train de chaque pli, avec repli hiérarchique.

## Erreur et antécédents

Sur les cinq plis 220319, les prix fermes contribuent **0,48314056** point à
la MAE globale S11 de 2,99084156, soit **16,1540 %** de l’erreur. Leur MAE
est 2,00307030. Le témoin zéro atteint 2,01019900, gain −0,00712871
sur ce segment, IC vendeur 95 % [−0,03389 ; +0,01900], favorable sur
3/5 plis. Les gains par pli sont −0,05023 / +0,03714 / −0,03204 /
+0,00209 / +0,00646.

Sur ces lignes S8 impose zéro et la correction géographique ne s’applique pas.
Le mélange S9/S11 vaut exactement 25 % de P22 partagé, parité maximale 0.
P22 partagé seul atteint 1,99313568 sur ce segment. Son gain sur S11 de
0,00993462 est instable, IC vendeur [−0,06595 ; +0,08743], avec 2/5 plis
favorables. Le gain global hypothétique serait 0,00239623 si seul ce segment
était remplacé. Cette comparaison descriptive n’est pas une sélection confirmée.

P2, dans `research/campagne_01/distribution.py::firm_exceptions`, avait déjà
appris et calibré une probabilité positive sur les prix fermes, puis utilisé
un quantile empirique conditionnel quand la probabilité dépassait 0,5.
Les résultats historiques `exceptions` sont disponibles dans
`research/campagne_01/bilan/scores.csv`. Le gain était nul sur 42, 2025 et
vendeur, et voisin de −0,00006 sur le protocole hybride. Les plis diffèrent
de P66. P22 a ensuite comparé zéro imposé et distribution partagée.

## Archives

[Diagnostic chiffré](diagnostic.json) · [Comparaison P22](comparaison_p22.json) ·
[Code](diagnostic.py) · [Comparaison complémentaire](comparaison_p22.py).
Les prédictions historiques sont alignées par identifiant et pli. Aucun nouvel
entraînement, aucune partition de confirmation, aucun envoi ni opération Git.
S11 reste inchangé.
