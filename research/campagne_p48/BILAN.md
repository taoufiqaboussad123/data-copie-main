# P48 · Structure spatiale des villes

Deux corrections apportent un petit gain exploratoire sur S11, sur les cinq plis de développement. S11 reste la référence officielle avec 2,90427 sur Kaggle.

| Modèle | MAE OOF | Gain sur S11 | IC bootstrap vendeur 95 % | Plis favorables |
|---|---:|---:|---|---:|
| S9 | 3,09992 | −0,10908 | — | — |
| S11 | 2,99084 | — | — | — |
| Zones radiales par ville | 2,98700 | +0,00384 | [0,00236 ; 0,00540] | 5/5 |
| Densité par ville | 2,98733 | +0,00352 | [0,00211 ; 0,00499] | 5/5 |

Les centres sont les médianes des coordonnées des négociables de chaque ville du train. Les zones utilisent les quartiles des distances au centre. La densité compte les voisins à moins de 0,02° hors vendeur, puis utilise les quartiles de ce compte dans le train. Les moyennes par classe sont rétrécies vers la moyenne de ville avec 20 observations fictives. Une petite correction fixe est ajoutée à S11 selon le nombre de voisins adaptatifs.

Les gains radiaux sont positifs dans neuf villes sur dix, avec −0,00011 à Agadir. Pour la densité, Kénitra perd 0,00016. Marrakech gagne 0,01128 avec les zones et 0,01229 avec la densité. Les résultats par ville sont descriptifs.

P7 avait étudié des coordonnées et des modèles locaux. P43 avait examiné les distances au centre et les voisinages. P48 ajoute des moyennes régularisées de classes calculées dans chaque train. Les cibles de validation sont masquées et la reconstruction de S11 concorde à 10⁻¹² près avec les archives. Les 5 000 tirages bootstrap par vendeur conditionnent sur les prédictions obtenues.

Les gains restent modestes sur des plis déjà explorés. Une confirmation séparée serait nécessaire avant de promouvoir une variante. Les partitions de confirmation restent hors de P48. Le calcul a pris environ 1,3 seconde, avec le CPU limité à la moitié des processeurs accessibles.

[Protocole](PROTOCOLE.md) · [Résultats par ville et par pli](results.json) · [Statistiques des villes](profiles.json) · [Prédictions](oof_aligned.npz) · [Code](run.py).
