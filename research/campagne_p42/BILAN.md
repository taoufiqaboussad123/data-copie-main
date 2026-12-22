# P42 · Apprentissage des franchissements

## Décision

**Conserver S9.** Le modèle complet obtient 3,32494 de MAE OOF contre 3,09992 pour S9. Le mélange 50/50 atteint 3,16729. Aucun candidat ne remplace S9. Le partage de pentes par bloc améliore toutefois le témoin direct sans ces pentes de 0,04028 sur cinq plis sur cinq. Ce résultat concerne cette famille de modèles et ne démontre pas une amélioration de S9.

## Méthode et contrôles

Le [protocole](PROTOCOLE.md) a été fixé avant le pilote. Les cinq plis externes sont ceux de 220319. Les auxiliaires A, B et D sont reconstruits dans chaque train externe avec cinq sous-plis. Les modèles de seuil apprennent sur les seuls négociables. Les prix fermes conservent exactement la prédiction S9. Les cibles de requête sont masquées avant construction des variables. Un contrôle du pilote remplace ces cibles par une valeur arbitraire et vérifie que les matrices de prédiction sont identiques.

Pour chaque seuil, le modèle estime la probabilité que la remise le dépasse. Une pente commune décrit les annonces, et le modèle complet ajoute des écarts régularisés pour quatre blocs de seuils. Les probabilités sont projetées en ordre décroissant avant l’interpolation de la médiane. Le témoin retire les écarts par bloc. La grille est tronquée à 40 et ne représente pas exactement toutes les valeurs possibles.

Sur le pilote interne 350001, la MAE du complet vaut 3,66495, contre 3,70388 sans écarts et 5,12745 pour la médiane constante. Le Brier intégré de 3 à 15 passe de 1,67358 à 1,64046. Les vérifications directionnelles du gradient ont des écarts inférieurs à 6 × 10⁻¹². Les normes infinies finales des gradients externes sont inférieures à 10⁻⁷. La projection a été nécessaire pour toutes les lignes des plis selon le critère numérique utilisé. L’amplitude des croisements avant projection n’a pas été sauvegardée.

Le pilote a pris 8,17 s. La projection prudente était de 75,67 s supplémentaires. Les cinq plis et le pilote ont pris 62,81 s selon le chronométrage du script, sous le plafond de 1 500 s. L’analyse des sorties a pris quelques secondes supplémentaires.

## Résultats

| Modèle | MAE globale | Pli 1 | Pli 2 | Pli 3 | Pli 4 | Pli 5 |
|---|---:|---:|---:|---:|---:|---:|
| S9 | 3,09992 | 3,28718 | 3,09799 | 3,00843 | 2,94090 | 3,16510 |
| P22 partagé | 3,18180 | 3,29068 | 3,21813 | 3,03960 | 3,06529 | 3,29530 |
| Sans écarts par bloc | 3,36522 | 3,56719 | 3,35580 | 3,39619 | 3,10612 | 3,40079 |
| Complet | 3,32494 | 3,52790 | 3,30183 | 3,34848 | 3,08928 | 3,35720 |
| 50 % S9 + 50 % complet | 3,16729 | 3,36516 | 3,15036 | 3,13966 | 2,98077 | 3,20048 |

Le gain est la perte du témoin moins celle du candidat. Complet contre S9 donne −0,22502, défavorable sur 5/5 plis. Les bornes bootstrap corrigées par vendeur sont [−0,27982 ; −0,17326]. Par marque–modèle, elles sont [−0,28150 ; −0,16943]. Complet contre sans écarts donne +0,04028, favorable sur 5/5 plis, avec bornes [0,01847 ; 0,06186] par vendeur et [0,01939 ; 0,06008] par marque–modèle. Les bornes sont les quantiles 1,25 % et 98,75 % de 10 000 tirages groupés. Elles sont conditionnelles aux prédictions archivées et ne corrigent pas la réutilisation historique des plis.

| Segment | n | S9 | Complet | Mélange |
|---|---:|---:|---:|---:|
| Négociables | 3 794 | 3,4486 | 3,7451 | 3,5374 |
| Prix fermes | 1 206 | 2,0031 | 2,0031 | 2,0031 |
| Professionnels | 2 043 | 2,5091 | 2,6891 | 2,5771 |
| Particuliers | 2 957 | 3,5081 | 3,7642 | 3,5751 |
| Km absent | 816 | 5,6512 | 5,9881 | 5,7579 |
| Anciens négociables sans km | 492 | 6,5385 | 7,0783 | 6,7229 |
| Remises ≥ 15 | 517 | 10,3702 | 11,1048 | 10,6902 |

Les segments se recouvrent. Les deux catégories de vendeur incluent les prix fermes. Les anciens sont définis par année ≤ 2011.

## Calibration et complémentarité

Sur les négociables, le Brier intégré 3–15 passe de 1,64023 sans écarts à 1,61135 avec écarts. Au seuil 3, le Brier passe de 0,17581 à 0,17057. Pour les 805 probabilités complètes entre 0,4 et 0,6, la moyenne prédite vaut 50,12 % et la fréquence observée 52,55 %. La perte absolue intégrée 3–15 du point prédit reste à 2,34281 contre 2,13300 pour S9. Le gain de calibration interne à la famille ne suffit donc pas à améliorer la décision finale.

La corrélation des résidus complets avec S9 vaut 0,9410 et les signes sont opposés sur 388 annonces. Le mélange prédéfini dégrade S9 de 0,06737 point. Une corrélation inférieure à un ne garantit pas un ensemble utile.

## Suites

Une architecture tabulaire à jetons de variables, embeddings de catégories et attention pourrait apprendre des interactions différentes d’une MLP sur colonnes encodées. Elle serait entraînée de zéro et devrait être comparée aux essais neuronaux et de distillation historiques sur les mêmes plis. Les MLP historiques étaient derrière leur référence. Avec 5 000 lignes, le risque de surapprentissage reste élevé. Un pilote sobre serait nécessaire après autorisation. Aucun réseau n’a été entraîné dans P42.

[Résultats détaillés](results.json) · [Prédictions OOF](oof_aligned.npz) · [Segments](segments.csv) · [Pilote](pilot.json) · [Exécution](run_info.json).

S9, les archives et les partitions 8173 et 9029 sont préservés. Aucune soumission, aucune opération Git, aucune donnée externe ou modèle préentraîné.
