# P70 — Copule de Bernstein, protocole gelé

Source scientifique P68, proposition 2. Uniquement `train.csv`, sans
`n_messages`, identifiants ni prix dans les covariables des deux marges.
S11 P45 sert exclusivement de témoin. Cinq plis 220319, pilote pli 1.
Les prix fermes sont prédits à zéro. Les prédictions restent directes.

## Marges et dépendance

- F(P|X) sur log-prix, Student à 5 degrés de liberté, position additive et
  échelle dépendant de l’année et de l’absence du km. Grille de prix de
  500 MAD, intervalles centrés sur le multiple le plus proche.
- G(Y|X) ordinal cumulatif à pentes partagées et seuils ordonnés pénalisés.
  Seuils 0, 0,3, 1, 3, 5, 8, 12, 16, 22, 30, 40, 100. Les deux masses sont
  exactes. Dans les autres classes, distribution empirique des valeurs train.
- X comprend caractéristiques techniques, usage, vendeur sans identifiant,
  contexte et coordonnées centrées par ville. Splines quadratiques à quatre
  nœuds quantiles, interactions année–km, catégories rares regroupées.
  Pénalité quadratique 5, échelle log bornée par transformation sigmoïde.
- Trois sous-plis internes génèrent les intervalles PIT de prix et de classe
  de remise. Les transformations et marges sont réestimées dans chaque
  sous-pli. Les marges finales sont ajustées sur le train externe complet.
- B0 indépendance F×G. B1 contrôle direct, même ordinal avec écart au log-prix
  médian conditionnel, écart train construit hors sous-pli. B2 copule de
  Bernstein degré 4, poids non négatifs, sommes lignes/colonnes 1/4,
  pénalité KL 25 vers l’indépendance. Vraisemblance des rectangles PIT.
  Comparer B2 à B0 isole la copule, B1 est le contrôle économique.
- Inverser la CDF conditionnelle sur l’intervalle de prix, puis les classes
  et leur distribution empirique. Vérifier masses, monotonie, normalisation,
  contraintes des poids et inégalités de médiane.

## Décision

Pilote sur pli 1. Étendre uniquement si B2 gagne ≥0,03 sur S11, dépasse
B1, et si le coût projeté tient dans 35 min. Tout réglage reste fixé avant
le pilote. Si B2 dégrade fortement S11, arrêt après un pli. Évaluer MAE,
calibration des marges, segments, sensibilité par ville et intervalles
descriptifs par blocs spatiaux. CPU limité à 50 %, un fil numérique.
Ne pas consulter les partitions de confirmation, ni soumettre ou utiliser Git.
