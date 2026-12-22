# P88 — Audit du dépôt et des données

Date de reprise : 18 décembre 2026. Les données et archives OOF ont été extraites dans le dépôt après le premier inventaire. L’audit ci-dessous a été relancé sur leur contenu réel. Les documents sources P0–P87 sont conservés; aucun historique n’a été modifié.

## Données présentes et intégrité

- `data/train.csv` : 5 000 lignes × 51 colonnes; `data/test.csv` : 3 000 × 50. Les prédicteurs concordent exactement après retrait de `discount`. Aucun ID n’est dupliqué ni partagé entre train et test.
- SHA-256 du train : `a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0`, égal au manifeste P83-quater-reprise.
- Les dix fichiers NPZ P83-quater, `results.json`, `MANIFESTE.md`, `integrite.json`, `resume.py` et `verify.py` ont chacun le SHA-256 attendu dans `verifications.json`. Les cinq plis de chaque graine ont 1 000 lignes; IDs correspondent aux indices; chaque validation est disjointe du train du pli; la couverture vaut exactement une fois par observation.
- P83 T4 est reproduit à la précision d’archivage comme `0,5 × S11 + 0,5 × T3`; sur les prix fermes S11 et T3 sont identiques. Les deux graines couvrent les mêmes 5 000 lignes et ne sont donc pas deux échantillons indépendants.
- Historique OOF 220319 : P31 (index, IDs, plis), P36 (index, IDs, cible, plis), P45 (IDs), P83-ter (cinq fichiers de pli) sont alignés; P83-ter et P31 ont les mêmes partitions (seule l’indexation des plis diffère de 1). Cela donne 28 colonnes de prédictions directes ou de variantes/blends archivées. Plusieurs sont dérivées ou dupliquées; cette matrice est un audit exploratoire, pas 28 experts indépendants.
- P86-bis ne contient qu’un pilote externe de 1 000 lignes; il est conservé hors de l’Oracle à couverture complète. P85 contient des features OOF, pas de nouvelles prédictions. Les soumissions test P87 concordent avec leurs empreintes; les cibles test restent cachées.

Les contrôles et empreintes recalculés sont dans `input_integrity.json`; le détail des familles d’OOF est dans `inventory.json`. `prepare_oof_inputs.py` reconstruit les matrices et refuse les écarts d’ID, de cible, de partition ou d’empreinte.

## Distribution de la cible et fuite

La cible `discount` est complète, prend 308 valeurs distinctes, est au dixième, de 0 à 39,4. Comptage exact : 1 787 zéros (35,74 %), 542 valeurs à 0,3 (10,84 %), aucune cible strictement entre 0 et 0,3, puis 2 671 valeurs au-dessus de 0,3. La médiane observée est 1,5. Ces masses sont confirmées directement depuis le CSV.

`n_messages` est manquant dans 10,28 % du train et dans 100 % du test : il ne doit pas être utilisé comme prédicteur. Les autres colonnes de prédicteurs sont identiques en train et test. Les IDs sont uniques, sans intersection. 129 identifiants vendeur sont partagés, soit 39,17 % des vendeurs test; cela ne crée pas de fuite de cible en soi, mais justifie le bootstrap groupé vendeur et une validation qui respecte explicitement les groupes si la tâche porte sur de nouveaux vendeurs.

Les distributions marginales de plusieurs champs numériques sont proches : KS train/test de 0,0227 pour l’année, 0,0267 pour le km, 0,0160 pour le prix affiché, 0,0208 pour cylindrée et 0,0355 pour latitude. Les taux de manquants diffèrent de 2,53 points pour la couleur, 1,57 pour la version et 0,92 pour le km. Ces contrôles marginaux ne certifient pas l’absence de drift conditionnel. Aucune cible de test n’est disponible.

Les rapports P83-quater documentent la procédure de génération des prédictions, les plis externes et les sous-plis PIT. La vérification présente confirme les partitions et la formule, pas une reproduction indépendante de tout l’entraînement historique. `n_messages` est indisponible au test et exclu par la politique historique de recherche.

## Historique pertinent P0–P87 et pistes invalidées

| Campagnes | Constat documentaire | Implication P88 |
|---|---|---|
| P0–P13 | Prix net, correcteurs, comparaisons de soumissions et diversification; le meilleur historique évolue ensuite vers les approches prix et géographie. | Ne pas reprendre une transformation sans distinguer son protocole de celui déjà testé. |
| P14 | Atomes 0/0,3 et queue logistique tronquée; modèle conditionnel 3,67830 vs témoin P12 3,18491 sur deux plis. | Une mixture à deux régimes de cette forme est invalidée. |
| P22, P29, P69 | Séquentiel/quantiles, masses séparées/troncature et CDF partagée; gains faibles ou défaites selon bilans. P69 A2 perd 0,49394 sur son pli. | Une régression distributionnelle n’est nouvelle que si sa formulation et sa validation diffèrent réellement. |
| P27–P38 | Familles directes, prix relatif, SVR/CatBoost, courbes partagées; P35 borne le mélange convexe global de cinq prédicteurs à 3,08681 à l’époque; P36 complet 3,20188 contre S9 3,09992. | Un nouveau mélange global de variantes proches est peu prometteur. |
| P39–P63 | Validations, vendeurs/géographie, alternatives locales et multiples familles; de nombreuses variantes sont rejetées ou limitées à un pli. | Vérifier les bilans détaillés avant toute reprise. |
| P64–P75 | Audits des effets, signaux conditionnels et corrections; plusieurs pistes descriptives n’ont pas de validation externe positive. | La corrélation descriptive des erreurs n’est pas un gain prédictif. |
| P76–P80 | Reconstruction du marché/comparables, dispersion, percentiles et alternatives locales. P77 dispersion légèrement liée à l’erreur absolue mais pas au résidu signé; P78 couverture stricte faible; P79 sur un seul pli n’apporte qu’environ 0,0005 vs comparaison commune; P80 règle choisie après observation sur 49 lignes, purement rétrospective. | La valeur marchande a été largement auditée; pas de modèle de prix « neuf » par simple renommage. |
| P81–P83 | Diversification et validation distributionnelle. P83 T4 satisfait les critères préenregistrés sur les deux graines : MAE 2,94481 et 2,95445, gains vs S11 de 0,05071 et 0,04018; 9/10 plis gagnés; IC regroupé archivé [0,01030; 0,08034]. | Meilleure référence locale documentée; le gain sur ancien négociable sans km n’est pas présent. |
| P84–P85 | Pas de grille monétaire robuste; style vendeur pas assez stable. | Pas de contrainte monétaire, ni de correction vendeur non validée. |
| P86–P86-bis | Association descriptive âge/remise à 15; le pilote Laplace perd face à S12, optimisation à la limite d’itérations. | Ne pas reprendre le mélange à deux régimes sans nouveauté démontrable. |
| P87 | S11 et S12 affichent tous deux 2,90427 public; leurs prédictions diffèrent mais le test n’a pas de cible observée. | Aucun réglage ni sélection à partir de cette égalité publique. |

Les bilans de toutes les campagnes restent la source détaillée; voir `research/HANDOVER.md` et les dossiers correspondants.

## Décision d’audit

L’intégrité nécessaire à l’Oracle est établie. Les matrices complètes sont produites pour P83-quater (deux seeds séparées) et pour les variantes OOF 220319. Les résultats sont dans `ORACLE_ANALYSIS.md`. Aucune campagne d’entraînement n’a encore été lancée dans P88. L’Oracle montre que l’optimisation de poids globaux a presque aucun effet; un gate conditionnel lourd n’est donc pas justifié par les résultats disponibles.
