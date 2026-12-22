# P40 · Plan d’action soumis à autorisation

## Règles de décision

Comparer les pertes absolues appariées sur les cinq plis historiques 220319, avec S9 effective comme témoin. Rapporter gain global, cinq gains par pli, segments, coût et corrélations des erreurs signées. Utiliser 5 000 rééchantillonnages par vendeur et une correction de Bonferroni pour les contrastes préenregistrés. Les intervalles sont conditionnels aux prédictions OOF. Les plis ayant été réutilisés, ces résultats restent exploratoires.

Classer les résultats après examen conjoint du gain et de l’incertitude.

- **Amélioration importante** si le gain est substantiel, stable et compatible avec un intervalle corrigé favorable. 0,03 est un repère pratique, sans condition absolue.
- **Amélioration modeste mais régulière** si le gain est plus petit, favorable sur au moins quatre plis et soutenu par l’intervalle et le coût. Proposer une confirmation indépendante après autorisation.
- **Résultat incertain** si les plis divergent, si l’intervalle recouvre zéro ou si le gain dépend d’un seul pli. Archiver sans promotion automatique.
- **Dégradation** si la perte est cohérente et l’intervalle défavorable. Documenter les segments et le coût.

Une baisse minuscule ne suffit pas à changer la référence. Ne pas optimiser les poids sur ces mêmes plis. Les partitions 8173 et 9029 restent réservées à une confirmation ultérieure autorisée.

## Priorité 1 · Alpha Ridge fixe

**Hypothèse.** Une régularisation fixe intermédiaire peut être plus stable que la sélection adaptative sur un substitut P25-bis. Alpha 5 est choisi ici pour son score moyen interne historique, sans prétendre qu’il est optimal.

**Protocole proposé.** Fixer alpha à 5 pour S8 et garder architecture, graines, variables, autres hyperparamètres et correcteurs inchangés. Construire les auxiliaires dans chaque apprentissage et chaque sous-pli. Réutiliser le pli 1 de `campagne_p25bis/fold_1.npz` seulement après vérification de sa provenance et parité. Calculer les quatre autres plis complets si autorisés. Comparer S8 alpha 5 à S8 alpha 1,5 et, à poids fixes, `S9 + 0,25 × (S8_alpha5 − S8)` à S9. Ce dernier mélange vaut 50 % S8, 25 % S8 alpha 5 et 25 % P22 partagé.

**Coût indicatif.** 10–25 min pour quatre plis, estimation incertaine. Le pli historique de 358 s incluait plusieurs alphas et de la sélection interne. Vérifier le coût d’un seul modèle sur un pli avant d’engager le reste. Arrêter si le plafond autorisé est atteint.

## Priorité 2 · Fragments de caractères de version

**Hypothèse.** Des fragments courts pourraient partager des informations de finition entre libellés rarement identiques. La couverture observée est élevée, mais la valeur supplémentaire après les variables existantes demeure inconnue. P4 utilisait des mots et des interactions marque–mot, P34 des règles techniques, et P38 des catégories regroupées.

**Protocole proposé.** Normaliser Unicode, casse et espaces, retirer les mots de marque et modèle, puis prendre les 64 trigrammes de caractères les plus fréquents par document, avec départage alphabétique. Construire le vocabulaire sur chaque apprentissage approprié, y compris dans les sous-plis du correcteur. Encoder leur présence binaire et garder un indicateur d’absence. Modifier uniquement la branche A de S8. Comparer `S9 + 0,375 × (A_modifiée − A_originale)` à S9, avec et sans le bloc, en conservant toutes les autres branches. Vérifier d’abord la parité du témoin sur un pli. Examiner les annonces à version inconnue, connue et absente, ainsi que les segments difficiles.

**Coût indicatif.** 2–5 min pour un écran de deux plis et 5–15 min pour cinq, à vérifier par un pilote. Les fréquences ne doivent jamais être calculées sur les lignes de validation. Une couverture élevée peut refléter des fragments génériques sans utilité prédictive.

## Ordre et limites

Ces deux expériences sont des propositions indépendantes. Aucun entraînement n’est autorisé par ce plan. Préenregistrer les variantes et plafonds avant exécution. Ne pas reprendre P15 ou P28 sans justification nouvelle et budget explicite. Utiliser seulement les données officielles, sans `n_messages` ni dérivés. Préserver S9 et les archives. Aucun envoi Kaggle ni opération Git.
