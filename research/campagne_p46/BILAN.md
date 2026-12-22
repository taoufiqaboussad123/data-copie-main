# P46 · Confirmation du voisinage adaptatif

**P45 est confirmé selon les critères préenregistrés.** S11 est préparé et contrôlé. Aucun envoi Kaggle n’a été effectué.

| Graine | S9 | P44 | P45 | Gain sur S9 | Gain sur P44 |
|---|---:|---:|---:|---:|---:|
| 460001 | 3,11237 | 3,01363 | 3,00173 | 0,11064 | 0,01190 |
| 460002 | 3,13507 | 3,03763 | 3,02707 | 0,10800 | 0,01056 |

P45 gagne sur 5/5 plis pour chaque comparaison et chaque graine. Les intervalles bootstrap vendeur à 95 % du gain sur P44 sont [0,00201 ; 0,02253] et [0,00073 ; 0,02147]. Sur S9, ils sont [0,08671 ; 0,13652] et [0,08387 ; 0,13487].

Les graines sont nouvelles et les annonces sont communes aux deux découpages. Les intervalles conditionnent sur les prédictions. La sélection passée sur les mêmes annonces limite la portée de la confirmation.

## Contrôles

S9 est reconstruit dans chaque train externe. Les cibles de validation sont masquées avant les prédictions. Les voisins sont sélectionnés dans le train, dans la même ville et chez un autre vendeur. La correction et les identifiants ont été reproduits à partir des indices de chaque pli. Le CPU était limité à 11 des 22 processeurs accessibles. Les graines 8173 et 9029 ont été consultées pendant P44 et restent hors de P46.

## S11

[CSV préparé](../../submissions/submission11_adaptive_geo.csv) contient 3 000 lignes contrôlées par le kit officiel. La recette applique à S9 complet la correction P45 avec au plus 20 voisins à moins de 0,04°, un coefficient 0,5 et un terme de régularisation 5. Les paramètres et empreintes sont dans le [manifeste](submission11_manifest.json). Le score public de S11 reste inconnu.

[Protocole](PROTOCOLE.md) · [Résultats](results.json) · [Code](run.py) · [Préparation S11](prepare_s11.py).
