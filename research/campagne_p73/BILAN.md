# P73 — Confirmation de P55 + P48

## Décision

**La combinaison n’est pas confirmée selon les critères préenregistrés.**
Elle améliore la moyenne sur les deux graines, mais les intervalles corrigés
contre S11 incluent zéro. Elle gagne seulement 3/5 plis sur la première
graine et 4/5 sur la seconde. S11 reste la référence officielle à
**2,90427 sur Kaggle**. Aucune préparation S12 n’a été lancée.

## Protocole

Deux nouvelles graines 730001 et 730002, cinq plis chacune. Les paramètres
S11, P55 ciblé et P48 radial sont ceux de P72. P55 applique P54 aux
annonces négociables, année ≤2011, kilométrage absent. P48 utilise les
zones radiales par ville. Les deltas archivés conceptuellement dans P72
s’additionnent, avec bornage individuel puis final à [0,100].

S11 est reconstruit dans chaque train selon la recette P46. Les cibles
externes sont masquées avant la prédiction. Les centres, quartiles, moyennes
et voisins des corrections proviennent exclusivement du train du pli.
Le contrôle de parité des corrections sur le premier pli historique donne
un écart maximal nul pour P55 et P48. Aucun réglage n’a été fait sur les
résultats des nouvelles graines.

Le bootstrap apparié rééchantillonne les vendeurs 10 000 fois. Les deux
découpages d’une même annonce restent dans le même groupe. Les intervalles
globaux sont corrigés par Bonferroni sur 18 comparaisons, six par graine
et six sur la moyenne des pertes. Ils conditionnent sur les prédictions.

## Résultats

| Graine | S11 | + P55 | + P48 | + les deux |
|---|---:|---:|---:|---:|
| 730001 | 3,016220 | 3,007199 | 3,012010 | **3,003111** |
| 730002 | 3,015978 | 3,007777 | 3,012023 | **3,003939** |
| Moyenne des pertes | 3,016099 | 3,007488 | 3,012016 | **3,003525** |

| Graine | Gain P55 | Gain P48 | Gain combiné | IC corrigé du gain combiné |
|---|---:|---:|---:|---|
| 730001 | 0,009021 | 0,004210 | 0,013109 | [−0,008562 ; 0,036133] |
| 730002 | 0,008201 | 0,003955 | 0,012039 | [−0,008966 ; 0,035187] |
| Moyenne | 0,008611 | 0,004082 | 0,012574 | [−0,007780 ; 0,034200] |

P48 seul gagne sur 10/10 plis, avec des intervalles corrigés positifs
[0,001902 ; 0,006742] et [0,001736 ; 0,006399]. Ajouter P48 à P55
gagne 0,004088 puis 0,003838, avec des intervalles positifs. Ajouter P55
à P48 gagne 0,008899 puis 0,008084, avec des intervalles incluant zéro.

### Gains du mélange par pli sur S11

| Graine | P1 | P2 | P3 | P4 | P5 |
|---|---:|---:|---:|---:|---:|
| 730001 | −0,012293 | 0,031621 | −0,007598 | 0,030176 | 0,023640 |
| 730002 | 0,008503 | 0,023479 | 0,009792 | −0,003637 | 0,022057 |

### Contributions au gain moyen

| Segment exclusif | n | Gain sur le segment | Contribution globale |
|---|---:|---:|---:|
| Anciens négociables sans km | 492 | 0,091401 | 0,008994 |
| Autres négociables | 3 302 | 0,005421 | 0,003580 |
| Prix fermes | 1 206 | 0 | 0 |

Les particuliers gagnent 0,023121 point en moyenne, les professionnels
perdent 0,002691. Ces catégories se recoupent avec les segments du tableau.

## Interprétation

La direction du gain moyen observé dans P72 se reproduit, mais la
stabilité du mélange est insuffisante. La correction radiale apporte un
petit gain plus régulier. L’incertitude liée à P55 domine celle de la
combinaison. Les deux graines redistribuent les mêmes annonces, et les
apprentissages se recouvrent. Ce ne sont pas deux échantillons indépendants.
La sélection historique des règles et la réutilisation des observations
limitent encore la portée des intervalles.

## Coût et archives

Reconstruction des dix plis en 835 secondes environ, analyse en 3 secondes.
Affinité CPU 11 processeurs sur 22, un fil numérique par bibliothèque.
[Protocole](PROTOCOLE.md) · [Résultats](results.json) ·
[OOF](oof_aligned.npz) · [État](status.json) · [Journal](workers.log).
Le code de lancement, de calcul et d’analyse est dans ce dossier.

Aucune donnée externe, aucune soumission ni opération Git. S11 et les
anciennes partitions de confirmation sont préservés.
