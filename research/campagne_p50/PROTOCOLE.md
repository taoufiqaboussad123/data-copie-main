# P50 · Information de la variable version

Utiliser uniquement les cinq plis de développement 220319 et les OOF S11 archivées. Préserver les partitions de confirmation. Les règles de texte, vocabulaires et transformations sont construits sur le train de chaque pli.

P4 avait testé des mots et interactions marque–mot dans la Ridge. P34 avait extrait des caractéristiques techniques et des états de cohérence. P38 regroupait la version brute en catégories rares. P40 avait décrit la couverture des trigrammes sans entraînement. P50 sépare les fragments de caractères, les termes et les extractions techniques dans deux modèles directs simples.

Diagnostic préalable sans ajustement de modèle sur chaque train de pli. Mesurer les fréquences documentaires et la couverture des versions. Retirer les mots de marque et modèle des fragments. Retenir les 64 trigrammes et 40 mots les plus fréquents, avec au moins dix documents par motif et départage alphabétique. Les règles techniques fixes de P34 servent à une ablation distincte.

Si le diagnostic confirme au moins 20 motifs de chaque famille et 50 % de couverture des versions renseignées, comparer un témoin structuré et trois ajouts séparés. Pour le prix net, Ridge alpha 10 sur log(prix normalisé × (1 − remise/100)), avec caractéristiques du véhicule sans prix affiché. Pour la remise, HGB quantile 0,5, 150 itérations, 15 feuilles, minimum 25 lignes par feuille, taux 0,05. Inclure le prix affiché et les attributs vendeur dans ce modèle. Les champs version manquante et longueur sont dans le témoin. Aucune cible auxiliaire n’est utilisée comme prédicteur.

Comparer les MAE directes et la règle fixe `clip(S11 + 0,25 × (prédiction ajout − prédiction témoin), 0, 100)`. Conserver S11 sur les prix fermes. Les prédictions S11 servent uniquement à cette comparaison externe. Calculer les intervalles appariés par vendeur avec 5 000 tirages. Aucun choix de poids après évaluation. Résultats exploratoires sur des plis réutilisés.

Limiter le CPU à la moitié des processeurs accessibles. Plafond 900 secondes, diagnostic inclus. Aucune soumission ni opération Git.
