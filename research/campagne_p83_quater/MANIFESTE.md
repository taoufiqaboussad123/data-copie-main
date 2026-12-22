# P83-quater — Confirmation figée

Deux nouvelles graines 84471613 et 84471614, KFold 5 plis mélangés. Recherche dans les archives textuelles de recherche avant calcul sans occurrence de ces graines. Les graines 8173/9029 ont servi à P44 et 460001/460002 à P46. Les observations restent communes aux partitions historiques.

Recette P83-ter intégralement conservée. S11 est reconstruit dans chaque train externe avec les trois branches S8, P22 partagé et le voisinage adaptatif S11. P22 utilise les mêmes graines de pli 1 à 5 que P46. T3 utilise trois sous-plis internes 830219, graines de modèles 3000+j, PIT 830830, neuf quantiles et interpolation historiques. Voisins de même ville, autre vendeur, rayon 0,04°, au plus 20, poids local 1 et poids global 5. T4 = 0,5 S11 + 0,5 T3. Prix fermes conservés à S11. Aucun ajustement.

Comparer S11, T3, T4 sur les mêmes observations externes. Intervalles bootstrap appariés par vendeur, 5 000 tirages, correction Bonferroni sur les trois contrastes pour chaque graine et le regroupement des deux graines. Le regroupement moyenne les pertes de chaque annonce sur les deux partitions avant bootstrap vendeur. Analyse par pli, ville et segments, couverture des voisins et niveaux locaux.

Passage pour T4 si gain positif sur chaque graine, au moins 8 plis favorables sur 10 et borne inférieure corrigée positive pour les deux graines et le regroupement. Budget de 900 s, arrêt du superviseur à 850 s. Deux processus au maximum, chacun limité à la même moitié des processeurs accessibles. Aucun entraînement en dehors de ces plis.
## Amendement opérationnel pendant le calcul

Le premier lot a pris environ 257 s, plus que prévu. Pour respecter le plafond, deux travailleurs supplémentaires sont autorisés pour les plis 4 et 5, avec verrous de reprise. Tous restent limités à la même moitié des processeurs accessibles. Cet amendement modifie uniquement l’ordonnancement, avant toute consultation des scores.
Au cours du deuxième lot, le pli 4 est également lancé séparément sous verrou, avec un plafond de 240 s. Le nombre maximal de travailleurs devient six, toujours sur la même moitié des processeurs. Aucune métrique n’a été consultée.
