# P72 — Complémentarité P55 / P48

Analyse sans entraînement sur les cinq plis 220319. P55 désigne ici
`p54_segment`, la correction ciblée exploratoire retenue dans P71, et P48
désigne `radial`, la variante zones radiales. Les variantes économiques,
disponibilité et densité ne sont pas incluses. Les quatre prédictions sont
S11, P55, P48 et clip(S11 + (P55 − S11) + (P48 − S11), 0, 100).
Les deltas sont ceux des prédictions archivées déjà bornées. Aucun poids
ou paramètre n’est ajusté.

Vérifier empreinte du train, identifiants, plis et parité S11, cible du
segment et provenance des deux corrections. Les scripts historiques
construisent les statistiques géographiques sur le train externe uniquement.
P55 ciblé reprend P54 sur les seules annonces négociables, année ≤2011,
km absent. Aucun résidu de validation ne sert à calculer les corrections.
La sélection historique du segment et des variantes limite l’inférence.

Mesurer MAE, gains appariés par pli et segment, couverture, corrélation et
signes des corrections, gain combiné au-delà de la somme des gains isolés.
Bootstrap apparié par vendeur, 10 000 tirages, graine 720072. Intervalles
percentiles simultanés approximatifs par Bonferroni sur les six comparaisons
globales. Les intervalles par segment sont descriptifs à 95 %.
Ils conditionnent sur les prédictions archivées et ne corrigent pas la
sélection historique. Ne pas consulter les partitions de confirmation.
