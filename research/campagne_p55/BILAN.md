# P55 · Anciens négociables sans kilométrage

## Décision

Conserver S11, référence Kaggle à **2,90427**. La correction économique et son extension par disponibilité ne produisent aucun gain utile. P54 restreint au segment reste une observation exploratoire, avec un intervalle couvrant zéro. Aucune nouvelle soumission.

## Méthode

Le segment fixé avant évaluation contient 492 annonces, année ≤2011, prix négociable et km absent. Le [protocole](PROTOCOLE.md) compare S11, P54 uniquement sur ce segment, une correction économique et son extension par indicateurs conjoints. Aucune imputation de kilométrage.

Les cinq plis sont ceux de 220319. Pour chaque pli, les prédictions internes de S11 sont reprises des archives P53, dont le quart de calibration était séparé de l’apprentissage et du pli externe. Les références de prix sont construites sur les trois autres quarts internes seulement. Le modèle médian régularisé apprend sur les résidus du quart interne, avec un poids 3 pour le segment et 1 ailleurs. Il n’est appliqué qu’au segment. L’apprentissage de S11 interne sur 3 000 lignes diffère de celui des prédictions S11 externes sur 4 000, ce qui peut limiter le transfert.

## Résultats

| Configuration | MAE globale | MAE segment | Gain segment |
|---|---:|---:|---:|
| S11 | 2,990842 | 6,355956 | — |
| P54 restreint | 2,980100 | 6,246793 | +0,109163 |
| Économie | 2,990817 | 6,355706 | +0,000251 |
| Économie + disponibilité | 2,990815 | 6,355690 | +0,000266 |

L’intervalle vendeur corrigé pour trois comparaisons du gain P54 restreint vaut [−0,05602 ; +0,30481] sur le segment et [−0,00769 ; +0,02980] globalement. Quatre plis sur cinq sont favorables dans les deux cas. La règle a été remarquée dans P54 sur ces mêmes plis, donc ce résultat n’est pas une confirmation indépendante.

Les coefficients standardisés des deux régressions sont tous nuls à la pénalisation fixée. Seuls de petits intercepts apparaissent sur deux plis. Le modèle testé exploite donc très peu les variables. Cela ne permet pas de conclure que toute information économique ou de disponibilité est inutile.

## Disponibilité et limites

Les 492 annonces présentent 38 motifs de manque sur les sept champs étudiés. Il n’y a aucun manque sur ces champs pour 118 annonces, un pour 197, deux pour 132 et au moins trois pour 45. Les groupes diffèrent en composition. Le diagnostic descriptif retrouve une corrélation de rang de −0,023 entre l’écart de prix et le résidu S11 dans le segment, avec des signes variables par pli. Les caractéristiques disponibles sont des indices indirects, sans mesure indépendante de l’état mécanique ou de la valeur intrinsèque.

Les résultats par vendeur, les intervalles et les coefficients sont dans [results.json](results.json). Les descriptions complémentaires sont dans [diagnostic.json](diagnostic.json). Les intervalles sont conditionnels aux prédictions et les plis sont déjà très explorés.

## Reproduction

Depuis la racine, exécuter `python -B -m research.campagne_p55.run`, puis `python -B -m research.campagne_p55.diagnostic`. Le calcul principal a pris environ 5,5 secondes grâce à la réutilisation des archives compatibles. [OOF](oof_aligned.npz) · [Code](run.py). Données officielles uniquement, sans `n_messages`. Les partitions 8173 et 9029 et S11 restent inchangés. Aucune opération Git ou soumission Kaggle.
