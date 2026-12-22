# P40 · Réexamen des opportunités

## Décision

S9 reste la référence, avec 3,09992 en OOF historique et 3,01505 sur Kaggle. Aucun entraînement n’a été lancé. Deux pistes au maximum sont proposées dans [PLAN.md](PLAN.md). Elles attendent une autorisation.

## 1. Expériences incomplètes

Le gain correspond à la MAE de référence moins celle du candidat. Les références, plis et objectifs diffèrent entre campagnes. Les chiffres ne sont donc pas directement comparables.

| Campagne | Hypothèse et travail réalisé | Limite et résultats | Coût et décision |
|---|---|---|---|
| [P15](../campagne_p15/BILAN.md) | Corriger seulement si une action est fiable. Arbre peu profond et actions fixes 0, ±3, ±7, avec séparation des vendeurs pour la calibration. | Écran sur cinq plis des OOF P12, sans reconstruction entièrement imbriquée des modèles de base. Abstention sur 100 % des lignes, gain 0 et IC [0, 0]. La confirmation imbriquée n’a pas été lancée après ce résultat nul. | Écran 1,9 s. Ancienne estimation de confirmation 25–55 min. Faible priorité, aucun signal pour justifier cette dépense. Cela ne rejette pas toute politique de correction. |
| [P25-bis](../campagne_p25bis/BILAN.md) | Choisir alpha Ridge parmi 0,5, 1,5, 5, 15. Deux plis internes sur un substitut HGB de la branche A, puis S8 complet pour le choix retenu. | Cinq plis externes pour la procédure adaptative, seulement un pli pour chaque alpha fixe. MAE 3,11304 contre S8 3,12259, gain 0,00955, 2/5 plis favorables, IC corrigé [−0,00870 ; +0,02780]. Choix 15, 5, 0,5, 1,5, 1,5. La sélection complète de S8 en interne n’a pas été évaluée. | Au plus 14,7 min déjà comptées. Quatre plis supplémentaires à alpha fixe 5 seraient une nouvelle comparaison, pas la confirmation de l’adaptatif. Estimation grossière 10–25 min, à vérifier par pilote. Piste prioritaire modeste, sous réserve d’autorisation. |
| [P28](../campagne_p28/BILAN.md) | Calibrer les probabilités et quantiles P22 et intégrer les masses à la décision finale. Un pli complet, avec correction déterministe des prix fermes. | S9 3,28718, combinaison 3,27427, gain 0,01291 sur ce seul pli. Intégration brute 0,00983, correction limitée 0,00702. Résidus corrélés à 0,99929. Premier pli sauvegardé, second interrompu sans sortie externe. | 368,84 s pour le pli sauvegardé, arrêt sur budget écoulé de 2 920 s, première tentative estimée à 250 s. Quatre plis à coût identique représenteraient environ 25 min, potentiellement davantage. Faible priorité face au gain et à la redondance. Reprise exigerait sauvegarde par sous-pli et plafond ferme. |

Pour P25-bis, le pli 1 fixe donne 3,32646 à alpha 5 contre 3,34052 à 1,5. Sur le substitut interne, les moyennes sont 3,40687 et 3,41205. Alpha 15 donne un meilleur premier pli, 3,28902. Ces observations ne permettent pas d’affirmer qu’alpha 5 est optimal. La réutilisation des mêmes plis pour choisir cette piste rendrait son résultat exploratoire.

## 2. Variable version

Le diagnostic [reproductible](diagnostic.py) lit les CSV officiels sans `n_messages`, les OOF S9 archivées et les indices des plis 220319. Il vérifie leur alignement et retrouve 3,09991967. Les comptes des fragments sont construits sur l’apprentissage de chaque pli. Les statistiques test sont descriptives et n’utilisent aucune cible test. Les détails et empreintes figurent dans [diagnostic.json](diagnostic.json).

- Sur 5 000 lignes, 3 332 versions sont renseignées, avec 2 971 chaînes distinctes et 2 666 chaînes présentes une seule fois.
- En validation, 577 des 3 332 versions renseignées sont déjà présentes dans le train du pli. Aucune n’a au moins cinq occurrences. Sur le test, 421 des 1 952 versions renseignées sont connues du train complet.
- Après retrait des mots de la marque et du modèle, la fraction moyenne des mots présents dans le vocabulaire d’apprentissage atteint 97,1 % par annonce renseignée. Pour les fragments de trois caractères, elle atteint 99,0 %. Ces fractions comptent les éléments distincts par annonce. Elles ne mesurent pas leur pouvoir prédictif.
- Avec les 64 fragments les plus fréquents du train, 3 331 des 3 332 versions de validation ont au moins un fragment retenu. Environ 9,3 fragments sont actifs par version. Les motifs peuvent aussi capter des espaces et des morceaux génériques.
- MAE S9 descriptive de 3,26388 sur les 1 668 versions absentes, 3,07477 sur les 2 755 versions présentes inédites et 2,74604 sur les 577 versions vues. Ces groupes diffèrent aussi par leur composition. La différence ne prouve aucun effet causal de la version.

### Ce qui a déjà été essayé

| Campagne | Représentation et limite |
|---|---|
| P4 | Termes de version et interactions marque–terme dans une Ridge auxiliaire, vocabulaire filtré, puissance textuelle et longueur. Gain −0,02979 sur deux plis. |
| [P34](../campagne_p34/PROTOCOLE.md) | Règles techniques fixes pour cylindrée, portes, carburant, moteur et boîte, états de cohérence et intégration économique. Le meilleur gain rapporté est faible, environ 0,00582, sur trois plis favorables. Les règles ne couvrent pas toutes les finitions. |
| [P38](../campagne_p38/BILAN.md) | Version comme catégorie native, regroupée sur le train négociable, minimum deux occurrences et maximum 200 modalités par champ. Seulement 37 des 2 499 négociables à version renseignée conservent leur libellé distinct. L’effet propre de la version n’est pas isolé. |
| [P37](../campagne_p37/BILAN.md) | Prix relatif dans une représentation à huit variables. Gain régulier, modèle global inférieur à S9. Aucun test de fragments de version. |

Un libellé exact rare peut néanmoins partager des morceaux avec d’autres libellés. P4 a déjà testé les mots et leurs interactions avec la marque. Une représentation de fragments de caractères courts est distincte de ces mots et des règles techniques P34. Son intérêt supplémentaire reste à démontrer.

## 3. Révision des décisions

La limite absolue de 0,03 est retirée. Classer chaque comparaison appariée selon les règles du [plan](PLAN.md). Vérifier la régularité, l’intervalle, le coût et les segments avant toute promotion. Les plis historiques ont été réutilisés de nombreuses fois. Un résultat favorable sur ces plis reste exploratoire.

## 4. Priorités

1. Alpha fixe 5 dans une modification contrôlée de S9, pour terminer une comparaison laissée partielle par P25-bis. Gain potentiel modeste, coût moyen, preuve actuelle faible.
2. Fragments de caractères de version dans une seule branche économique. Couverture forte, nouveauté limitée et gain incertain, coût moyen. Vérifier que le bloc apporte quelque chose au-delà des variables existantes.

Les deux propositions sont indépendantes. P15 et P28 sont conservées sans reprise immédiate. Aucun fichier historique ni modèle S9 n’a été modifié. Aucune soumission ni opération Git. Les partitions réservées 8173 et 9029 n’ont pas été consultées.
