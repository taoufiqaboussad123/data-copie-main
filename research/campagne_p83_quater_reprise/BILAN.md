# P83-quater — Bilan final

## Décision

**T4 satisfait les critères préenregistrés.** Les deux graines donnent un gain moyen positif et 9 plis sur 10 sont favorables à T4 contre S11. Les intervalles corrigés sont positifs pour les deux graines et le regroupement. La confirmation est encourageante sur ces données, avec une réserve importante sur les véhicules anciens sans kilométrage.

| Graine | S11 | T3 | T4 | Gain T4 sur S11 | IC corrigé du gain |
|---|---:|---:|---:|---:|---|
| 84471613 | 2,99551 | 2,98768 | 2,94481 | +0,05071 | [0,01546 ; 0,08807] |
| 84471614 | 2,99462 | 3,01991 | 2,95445 | +0,04018 | [0,00026 ; 0,07904] |

Le gain regroupé vaut +0,04544 [0,01030 ; 0,08034]. La borne inférieure de la seconde graine est proche de zéro. T3 seul ne présente pas de gain robuste. T4 combine à poids égaux S11 et T3.

## Gains par pli

| Graine | Pli 1 | Pli 2 | Pli 3 | Pli 4 | Pli 5 |
|---|---:|---:|---:|---:|---:|
| 84471613 | +0,03052 | +0,07188 | +0,01799 | +0,12950 | +0,00364 |
| 84471614 | +0,05017 | +0,07126 | −0,00458 | +0,03917 | +0,04489 |

Les MAE individuelles des plis et les résultats par segment et ville sont dans [results.json](results.json).

## Segments et géographie

Sur les 492 anciens négociables sans kilométrage, T4 perd 0,12106 point pour 84471613 et 0,02453 pour 84471614. Sur toutes les annonces sans kilométrage, les pertes sont respectivement 0,06534 et 0,02043. Le gain global ne s’étend donc pas à ce segment difficile. Les prix fermes restent inchangés.

Parmi les grandes villes, Agadir perd 0,03989 et 0,06373 point. Rabat gagne 0,07221 et 0,08842, Marrakech 0,10872 et 0,07205. Oujda change de signe. Ces résultats descriptifs ne justifient aucun réglage local sur ces mêmes données.

## Contrôles et limites

Les quatre plis archivés ont été copiés sans recalcul après vérification des indices, identifiants, bornes, PIT et de la formule T4. Les six autres ont été produits par la fonction historique avec les graines, voisinages et poids figés. Les cibles externes sont masquées pour la prédiction et les PIT proviennent de sous-plis du train externe. Les dix plis ont été contrôlés après calcul. Les archives initiales sont restées intactes.

Le bootstrap apparié utilise 5 000 tirages de vendeurs et une correction de Bonferroni sur neuf contrastes. Les deux graines réutilisent les mêmes annonces, et les intervalles conditionnent sur les prédictions. Cette confirmation locale ne prédit pas un score Kaggle.

Le calcul supplémentaire a pris environ 600 secondes, avec une affinité limitée à 11 processeurs logiques. Aucun nouveau modèle n’a été sélectionné après lecture des résultats.

## Archives

[Manifeste](MANIFESTE.md) · [Intégrité des sources](integrite.json) · [Vérifications et SHA-256](verifications.json) · [Résultats](results.json) · [Code de reprise](resume.py) · [Code de contrôle](verify.py). Les dix fichiers `fold_*.npz` contiennent les prédictions hors pli.

S11 est préservé. Aucun S12 généré, aucune soumission Kaggle ni opération Git.
