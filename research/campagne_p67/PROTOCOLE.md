# P67 — Audit structurel descriptif

## Portée

Uniquement les CSV officiels et les bilans locaux pour l’historique.
Aucun ajustement de modèle. Les comparaisons descriptives concernent le train
et les plis de développement 220319. Le test fournit seulement des comptes de
variables, sans cible. Aucun pli réservé n’est utilisé.

## Contrôles prévus

- Valeurs et précision des chaînes numériques brutes, avant conversion pandas.
- Grilles de prix et km après normalisation historique. Comparer multiples
  de 10 000, 1 000, 100 et autres, sans utiliser de remise pour les définir.
- Fréquences conjointes de puissance fiscale, cylindrée et carburant, puis
  carrosserie, portes et sièges. Contrôler en validation la fréquence du mode
  observé dans le train, avec au moins 20 observations et une pureté de 80 %.
  Une différence au mode ne prouve pas une erreur de saisie.
- Motifs exacts des absences techniques, et co-absences de toutes les colonnes.
- Cohérence entre annonces d’un même vendeur pour type, ville, vérification,
  ancienneté et nombre d’annonces. Comparer uniquement aux autres annonces
  du train externe et signaler le support disponible.
- Histogrammes descriptifs des prix, km et cylindrées normalisés par type de
  vendeur, pour rechercher d’éventuels modes. Les pics dépendent des classes.

## Interprétation

Pour les contrastes prédéfinis, calculer les écarts de médiane de remise
dans des strates prix ferme, vendeur, âge ≤2011 et km absent, lorsque
chaque groupe comporte au moins cinq lignes. Pondérer par le minimum des
effectifs. Rapporter support et stabilité sur les cinq plis. Un contraste
descriptif n’est pas un gain de MAE. Écarter les répétitions documentées dans
les campagnes antérieures. Limiter la proposition à trois hypothèses nouvelles,
avec un protocole futur falsifiable, sans entraînement pendant P67.

Une première exploration a utilisé les OOF S11 hors du périmètre des CSV
officiels. Elle est écartée. Les résultats finaux sont recalculés uniquement
depuis les CSV officiels, sans OOF ni résidus de modèle.
