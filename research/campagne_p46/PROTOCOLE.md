# P46 · Confirmation du voisinage adaptatif

Graines nouvelles 460001 et 460002, cinq plis KFold mélangés chacune. Reconstruire S9 dans chaque train selon P44. Comparer S9, P44 (rayon 0,02°) et P45 adaptatif (20 voisins maximum à moins de 0,04°, distance euclidienne en degrés, égalités départagées par ordre du train). Même ville et vendeur différent. Correction fixe 0,5 × n/(n+5) × (m − M), où M est la moyenne des négociables de la ville du train. Prix fermes et absence de voisins conservent S9.

Confirmation si P45 gagne sur S9 et P44 en moyenne sur les deux graines, avec au moins quatre plis favorables sur cinq pour chaque comparaison et bornes bootstrap vendeur à 95 % positives. 5 000 tirages par graine. Les observations sont communes aux deux découpages. Aucune sélection de paramètres. CPU limité à la moitié des processeurs accessibles comme en P44. Préparer S11 uniquement après confirmation, sans envoi.
