# P75 — Correction quantile adaptative

## Phase 1

Segment fixé, négociables, année ≤2011, kilométrage absent. Résidu Y − S11.
Utiliser les OOF 220319 de P45/P55 et les A, B, D de P36 corrigé.
Vérifier l'alignement des indices et des références. P73 sert uniquement
de contrôle de sensibilité sur les mêmes annonces, avec de nouveaux plis.

Le ratio n'est pas défini plus précisément dans la demande. Opérationnalisation
retenue avant calcul, le rapport prix affiché / prix de référence hiérarchique
de P55. Son logarithme est le différentiel P55. La référence global →
marque → modèle → année utilise uniquement les prix du train externe.
Ce rapport est comparable à A et D, sans être nécessairement identique.

Mesurer moyenne, médiane et IC bootstrap vendeur 10 000 tirages.
Groupes descriptifs fixés, rapport <0,8, [0,8;1[, [1;1,25[, ≥1,25 ;
année ≤2005, 2006–2008, 2009–2011 ; dealer/private.
Corriger les intervalles des médianes des dix groupes, total inclus.
Évaluer l'association du rapport avec le résidu dans des cellules de
tertiles A × D, par rangs centrés dans chaque cellule, au moins 12 lignes.
Rapporter aussi les corrélations marginales avec A, B et D.

Le filtre de phase 2 exige un signal supplémentaire du rapport au-delà des
deux références A et D, avec |corrélation conditionnelle| ≥0,15, IC bootstrap
vendeur descriptif excluant zéro et même signe sur au moins 4/5 plis.
Ce seuil de dépistage vise un signal stable, pas une preuve d'efficacité.
Les biais médians seuls ont déjà été étudiés dans P55/P58. Si le filtre
échoue, arrêter sans entraînement.

## Phase 2 conditionnelle

Si le filtre passe, comparer des corrections locales de quantile 0,50,
0,55, 0,60, 0,65, 0,70, avec sélection de la correction et de son amplitude
uniquement dans les plis internes. Les résidus internes doivent provenir de
S11 ajusté sans les lignes de calibration et sans le pli externe. Comparer
S11, P55 et P72 sur les mêmes plis. Aucun changement hors segment.
Le budget total est de 15 minutes. Préserver S11 et les confirmations.

## Historique

P53 utilisait la médiane locale de résidus S11 ; P55 une médiane économique
L1 régularisée et P58 une médiane de résidus à amplitude interne. P36
testait des courbes médianes économiques et P72/P73 combinaient P55/P48.
La sélection locale du niveau de quantile est la nouveauté envisagée.
Aucun bilan autonome P74 n'a été trouvé dans les archives locales.
