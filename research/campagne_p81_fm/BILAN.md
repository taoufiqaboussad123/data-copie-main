# P81 — Diagnostic des machines de factorisation

## Décision

La piste reste à tester. Aucun modèle n’a été entraîné. Une factorisation de faible rang pourrait partager des interactions entre catégories, mais la rareté rend le risque de surapprentissage élevé.

## Structure des données

Sur les 5 000 annonces, on compte 54 marques, 488 modèles, 2 972 modalités de version en incluant l’absence, 10 villes et 2 types de vendeur. La version manque sur 1 668 lignes et 2 666 modalités n’apparaissent qu’une fois. Les 3 086 identifiants de vendeur sont très dispersés, dont 2 957 uniques. Il existe 16 indicateurs d’équipement et 1 442 combinaisons observées.

Les paires suivantes sont comptées sans utiliser la cible. La colonne « inconnues » compte les annonces dont la paire manque dans les quatre plis d’apprentissage de la validation 220319.

| Paire | Modalités | Lignes dans des paires de moins de 5 | Inconnues |
|---|---:|---:|---:|
| Marque × modèle | 489 | 437 | 112 |
| Modèle × version | 3 352 | 3 793 | 2 903 |
| Modèle × ville | 2 158 | 3 208 | 1 362 |
| Modèle × tranche d’année | 1 040 | 1 327 | 339 |
| Modèle × absence de km | 707 | 812 | 229 |
| Ville × type de vendeur | 20 | 0 | 0 |
| Vendeur × modèle | 4 794 | 4 990 | 4 698 |

Une interaction explicite modèle × version ou vendeur × modèle est souvent inconnue hors pli. Une FM peut réutiliser les facteurs des catégories connues, mais elle ne peut pas apprendre l’effet propre d’une modalité observée une seule fois.

À titre illustratif, les huit champs marque, modèle, version, ville, type de vendeur, tranche d’année, absence de km et tranche d’équipement totalisent 3 540 indicatrices brutes. Une FM de rang 2 aurait environ 10 620 coefficients linéaires et factorisés, hors variables numériques et équipements individuels. Après regroupement des catégories de moins de dix observations, ces champs représentent 240 indicatrices sur le train complet, soit environ 720 coefficients au rang 2. Les effectifs réels doivent être recalculés dans chaque pli. Ce regroupement efface une grande partie du détail de version.

## Complémentarité

Sur les sorties de développement P83-ter, la corrélation des résidus S11/T4 vaut 0,9823. Elle vaut 0,9786 sur les 492 anciens négociables sans km. Les signes s’opposent sur 3,98 % des lignes globales et 3,86 % de ce segment. Aucune prédiction FM n’existe ici. Sa complémentarité réelle avec S11 ou S12 reste inconnue.

## Nouveauté historique

- P10 factorisait l’interaction modèle–année de la valorisation auxiliaire. La FM proposée apprend directement la remise avec plusieurs champs.
- P13/P13-bis couplait valeur et négociation. Le présent modèle n’identifie pas de valeur latente économique.
- P20 a étudié la décomposition A/B, la diversification et un noyau quantile Nyström. Le noyau partage déjà de l’information de façon implicite, sans facteurs bilinéaires explicites par champ.
- P23 régularisait une valorisation hiérarchique. La structure proposée partage des vecteurs entre interactions.
- P63-A testait l’attention tabulaire. P63 proposait également des croisements neuronaux. Les interactions bilinéaires de rang faible sont plus contraintes que ces couches, mais l’idée de croiser les variables a déjà été explorée.
- P78 analysait des similarités et des résidus par sous-population. Aucun modèle de factorisation multi-champs n’y est entraîné. Aucun dossier d’exécution autonome P81 n’a été trouvé dans les archives locales consultées.

La nouveauté potentielle concerne le partage bilinéaire multi-champs sous perte absolue. Elle ne garantit aucun gain par rapport à la géographie de S11/S12.

## Protocole

Le [protocole proposé](PROTOCOLE_PROPOSE.md) compare un rang 0, un témoin avec croisements explicites régularisés, puis les rangs 2 et éventuellement 4. La perte absolue cible la médiane. Les transformations, regroupements et choix de régularisation sont internes aux plis. Priorité à un pilote économique avant validation complète.

Les analyses sont descriptives sur les plis de développement 220319. Les partitions de confirmation n’ont pas été consultées. Aucun score nouveau, aucune soumission ni opération Git.

[Résultats](results.json) · [Effectifs des interactions](interactions.csv) · [Script](diagnostic.py).
