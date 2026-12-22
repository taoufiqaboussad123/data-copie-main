# P76 — Audit fondamental, sans entraînement

Sources locales officielles et OOF S11/P45, rapports P0–P75. Aucun accès
aux partitions de confirmation. Le bilan autonome P74 n'a pas été retrouvé.
Les analyses sont descriptives et exploratoires.

Les deux premières pistes ont été filtrées par leur support. Le rapport
final examine aussi une piste distincte, la fiabilité du voisinage par
dispersion entre vendeurs, en gardant le nombre de voisins fixe.

Pour ce contrôle, reconstruire exactement P45 depuis les autres plis.
Calculer l'erreur type agrégée par vendeur des remises voisines, avec
correction du nombre de vendeurs, uniquement si au moins deux sont
présents. Comparer cette incertitude au gain de S11 sur S9, dans des
cellules de nombre de voisins, amplitude et signe de correction.
Rapporter les corrélations de rang par pli et les intervalles conditionnels
par vendeur et par blocs spatiaux. Ce diagnostic ajouté après examen du
support des premières pistes reste exploratoire.

Deux questions exploratoires sont examinées avant de recommander une piste.

1. **Concentration des vendeurs concurrents.** Pour chaque annonce, dans
   le train du pli, chercher les négociables de même ville, marque, modèle,
   à ±3 ans, hors vendeur. Sur au moins cinq références et deux vendeurs,
   calculer HHI = somme des parts de vendeurs au carré. Étudier son
   association au résidu S11 dans des cellules de nombre de références,
   type de vendeur et classe d'année. Comparer au simple nombre de
   références. La taille du marché et sa concentration sont distinctes.
2. **Lot de saisie d'annonces.** Dans un même pli de validation, former des
   paires de négociables de même vendeur, ville, classe d'année et de prix,
   mais de modèles différents. Comparer l'écart absolu de résidus lorsque
   mois, jour de semaine, heure et format de saisie (photos, titre par
   tranches de 5 caractères, description par tranches de 20) coïncident.
   Permuter les signatures à l'intérieur des cellules de paires, par
   vendeur et pli. Rapporter le support et une comparaison descriptive.

Les deux réponses d'une paire sont hors du train qui a produit S11.
Les prix sont normalisés. Les associations ne prouvent aucun mécanisme.
Les résultats ne seront pas utilisés pour ajuster un modèle dans P76.
