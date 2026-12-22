# P89 — Apprentissage conditionnel des résidus

## Historique vérifié

P88 précise qu'aucun correcteur T4 n'a été entraîné dans cette campagne. Cela ne signifie pas que les correcteurs soient inédits : P6/P10/P17/P20 ont utilisé des corrections résiduelles imbriquées et P32 a mesuré un pilote interne dont le gain de 0,01741 était sous son seuil de 0,02; ce bilan ne l'a pas évalué sur ses plis externes. Certains correcteurs font partie de recettes antérieures à T4. Une reprise sans hypothèse nouvelle serait un doublon.

## Diagnostic OOF du signe résiduel

J'ai calculé `r = discount - T4_OOF` avec les prédictions externes archivées des deux seeds P83. C'est un diagnostic descriptif, pas l'ajustement d'un correcteur. Les seeds couvrent les mêmes observations; les plis et segments ont aussi été examinés à travers plusieurs campagnes, donc les chiffres ne constituent pas une confirmation indépendante.

Sur les groupes les plus pertinents, les médianes de résidus par pli sont généralement 0. Le groupe ancien, négociable et sans km a une médiane des médianes de plis de -0,166 (seed 84471613) et -0,068 (84471614); ses médianes de pli sont positives seulement sur 2/5 puis 1/5 plis. Les annonces sans km ont une médiane des médianes égale à 0 sur les deux seeds. En parallèle, la moyenne des résidus de pli est positive, notamment sur ce groupe difficile (+0,97 et +1,21) : cela traduit une queue d'erreurs positives sans établir un déplacement stable de la médiane conditionnelle. Les moyennes et les médianes racontent donc des choses différentes, comme attendu sous MAE.

Résultats par pli et segment : `residual_diagnostic_folds.csv`, synthèse : `residual_diagnostic_summary.csv`. Ces diagnostics ne démontrent pas l'absence de tout signal non linéaire; ils ne montrent pas de biais médian simple et stable qui justifierait un correcteur de population.

## Pourquoi aucun correcteur P89 n'est ajusté

Pour tester `T4 + alpha * correction` correctement, chaque prédiction T4 servant à former les résidus du correcteur d'un pli externe doit être produite par un T4 réentraîné sans aucune cible du pli externe, dans une couche intérieure supplémentaire. Les OOF P83 seules ne suffisent pas : les modèles qui produisent les résidus des autres lignes ont pu utiliser les cibles du pli externe dans leur train. Un correcteur entraîné directement sur ces résidus puis évalué sur le pli externe aurait une contamination indirecte.

Les NPZ P83 contiennent les prédictions externes, `train_idx` et `pit_train`, mais pas une matrice de T4 strictement cross-fittée pour chaque pli du correcteur. Le dépôt ne contient pas de modèle T4 sérialisé réutilisable pour produire cette couche interne à faible coût. Refaire la recette T4 à l'intérieur de chaque pli demanderait une campagne coûteuse, après plusieurs antécédents résiduels et sans hypothèse préalable de gain >=0,02. Le seuil de lancement n'est pas satisfait.

## Décision

**Aucun correcteur résiduel P89, aucune prédiction OOF de correction.** C'est un arrêt de protocole, pas une preuve que tous les résidus T4 sont irréductibles. Une reprise serait justifiée seulement si des prédictions de base imbriquées sont archivées et si un diagnostic fait sans consulter les plis externes révèle une hétérogénéité de médiane stable. Si reprise : comparer GAM régularisé, arbre peu profond et partial pooling; sélectionner alpha dans les plis internes; bootstrap vendeur apparié; arrêt si gain <0,01 ou direction instable.
