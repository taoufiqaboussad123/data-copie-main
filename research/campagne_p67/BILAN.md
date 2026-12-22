# P67 — Audit structurel des CSV

## Décision

**Aucune nouvelle hypothèse suffisamment étayée à retenir.** Les structures
observées sont déjà étudiées, peu supportées ou instables. Cela ne démontre
pas un plafond théorique de performance. S11 reste la référence.

## Périmètre et méthode

Les statistiques finales utilisent uniquement `train.csv` et `test.csv`.
Les cibles du test sont exclues. Les contrastes de remise utilisent uniquement
le train, sans modèle. Les références de cohérence sont des tableaux de
fréquences des variables, construits sur les autres plis 220319. Les contrastes
de médianes sont descriptifs et ne mesurent pas un gain de prédiction.

Une première exploration a utilisé les prédictions OOF S11 hors du périmètre
des CSV officiels. Ces calculs ont été écartés et remplacés par les analyses
ci-dessous, recalculées depuis les seuls CSV. Aucune nouvelle prédiction ou
modification de S11 n’a été produite.

## Contrôles et conclusions

| Structure | Preuve quantitative | Mécanisme possible et décision |
|---|---|---|
| Unités brutes | Prix brut < 1 000 sur 63 lignes train et 34 test. Cylindrée brute > 10 sur 229 et 118. | Les unités peuvent différer. Les règles de normalisation et les indicateurs de format existent déjà dans S11 depuis P4. Aucun nouveau cas démontré. |
| Précision du prix | Après normalisation, 253 prix sont multiples de 10 000, 2 232 de 1 000 et 2 515 de 100 seulement. Contraste de médianes de remise, ajusté ville, prix et profil, −0,007 point, avec signes variables selon les plis. | Une grille peut refléter la manière de saisir un prix. P51 avait déjà examiné les prix ronds et km arrondis. Pas de nouvelle piste robuste. |
| Puissance fiscale et cylindrée | 91 couples cylindrée arrondie au dixième–carburant. 28 ont au moins 20 lignes. Aucun de ces 28 n’atteint 80 % de puissance fiscale modale. | Plusieurs puissances peuvent coexister. Le contrôle préspécifié ne révèle pas de règle quasi déterministe, donc aucun indicateur de divergence retenu. |
| Carrosserie, portes, sièges | 622 lignes ont un groupe suffisamment fourni et pur pour le contrôle. 84 divergent du nombre de sièges modal. Les contrastes de remise par pli sont +2,40, −0,25, +0,70 sur les trois plis comparables. | Les configurations peuvent varier pour une même carrosserie. Support limité et instabilité, sans preuve d’erreur de saisie. P34 examinait déjà la cohérence texte–structure. |
| Absences techniques | 3 519 lignes complètes sur les cinq champs, 1 285 avec une absence, 182 avec deux, 13 avec trois et une avec quatre. 109 motifs sur l’ensemble des variables du train. | Le processus de saisie peut varier. P51 et P55 ont déjà étudié la disponibilité conjointe. Le contraste ajusté global de −0,141 point reste instable. |
| Vendeur répété | Sur 129 identifiants répétés, 128 couvrent plusieurs villes, aucun plusieurs types. Les valeurs de tenure et de nombre d’annonces varient pour les 129. Sur 2 025 lignes avec au moins deux autres annonces du vendeur dans le train du pli, 445 divergent pour ville, type ou vérification. | Ces champs ne sont pas des invariants observés. Le contraste ajusté est +0,124 point, avec 2/5 plis positifs. Les variations peuvent refléter la définition des champs. Aucun signal stable établi. |
| Distributions et équipements | Les intervalles de cylindrée 2,0–2,2 L et 1,6–1,8 L sont fréquents chez les deux types de vendeur. Le limiteur et le régulateur sont présents ensemble sur 1 531 lignes et diffèrent sur 487. | Plusieurs concentrations sont visibles, dépendantes des classes choisies. P1/P33 ont déjà étudié les équipements. Aucun nouveau régime prédictif identifié. |

Les tests descriptifs utilisent les seuils indiqués dans [PROTOCOLE.md](PROTOCOLE.md).
Pour les contrastes, chaque cellule doit contenir au moins cinq lignes de
chaque côté. Les cellules sont pondérées par le plus petit effectif. Les
contrastes sont sensibles aux strates et ne démontrent aucune causalité.

## Historique et décision expérimentale

Le balayage a porté sur 122 bilans, rapports et protocoles locaux, avec
vérification ciblée de P4, P33–P34, P38, P40, P50–P51, P55 et P66.
[refinement.json](refinement.json) recense les mentions historiques et leur
provenance. Les plans sont distingués des résultats dans les bilans. Aucun
nouvel entraînement n’est recommandé sur la seule base de ces constats.

## Archives et reproduction

[Résultats](results.json) · [Contrôles](refinement.json) ·
[Structure](structure.json) · [Absences](missing_pairs.csv) ·
[Options](option_pairs.csv) · [Histogrammes](histograms.csv).
Exécuter `python -B research/campagne_p67/audit.py`, puis `refinement.py`
et `structure.py` depuis ce dossier avec l’environnement du projet.
Les colonnes des masques d’absence sont décrites dans `structure.json`.
Les partitions réservées sont intactes. Aucun entraînement, envoi ou travail Git.
