# P3 · Confirmation locale de decote_net

**Décision du 13 décembre 2026 — candidat confirmé pour une éventuelle cinquième soumission.** Le gain moyen est de 0,08758 point de remise sur deux partitions réservées, soit 2,66 % de la MAE stricte. Aucun ajustement, aucune prédiction de test ni préparation de soumission. Le meilleur score public antérieur reste 3,31446 pour une autre recette.

| Partition | MAE stricte | MAE decote_net | Gain | IC à 95 % du gain |
|---|---:|---:|---:|---:|
| 731 | 3,29079 | 3,19289 | 0,09790 | [0,05166 à 0,14481] |
| 1907 | 3,29653 | 3,21926 | 0,07727 | [0,02294 à 0,13407] |
| Moyenne | 3,29366 | 3,20607 | 0,08758 | [0,04469 à 0,13148] |

Les critères prévus sont satisfaits. Le gain dépasse 0,02 en moyenne et reste positif sur chaque partition avec une borne basse positive. Le contrôle antérieur par vendeurs séparés gagnait 0,08655 contre la référence stricte, dans la limite prévue de 0,01 de dégradation. Le gain de confirmation reste inférieur au seuil indicatif de 0,10 pour qualifier le progrès de substantiel. Le score de sélection de 3,18923 provenait d’autres partitions. Retenir 3,20607 pour décrire P3.

## Résultats par pli

| Partition | Pli | Stricte | Candidat | Gain | IC à 95 % du gain |
|---|---:|---:|---:|---:|---:|
| 731 | 1 | 3,03006 | 3,01120 | 0,01887 | [−0,08749 à 0,11533] |
| 731 | 2 | 3,34180 | 3,21835 | 0,12345 | [0,02196 à 0,22297] |
| 731 | 3 | 3,32511 | 3,19464 | 0,13047 | [0,01822 à 0,23903] |
| 731 | 4 | 3,33137 | 3,26593 | 0,06544 | [−0,03484 à 0,17379] |
| 731 | 5 | 3,42559 | 3,27433 | 0,15126 | [0,05421 à 0,24835] |
| 1907 | 1 | 3,42278 | 3,24924 | 0,17353 | [0,06720 à 0,28362] |
| 1907 | 2 | 3,28487 | 3,20298 | 0,08190 | [−0,02493 à 0,19439] |
| 1907 | 3 | 3,33569 | 3,28163 | 0,05406 | [−0,06153 à 0,16760] |
| 1907 | 4 | 3,23097 | 3,22976 | 0,00121 | [−0,10983 à 0,11804] |
| 1907 | 5 | 3,20832 | 3,13269 | 0,07563 | [−0,02315 à 0,17473] |

Dix gains positifs, dont six intervalles par pli incluent zéro. Les dix plis ne constituent pas dix réplications indépendantes. Les deux KFold mélangés de cinq plis réutilisent les mêmes 5 000 cibles. Les partitions étaient réservées, les véhicules avaient déjà participé aux phases précédentes.

## Résultats par segment

Les lignes après les prix fermes ne portent que sur les prix négociables. Ancien signifie immatriculé en 2011 ou avant.

| Segment | n | Stricte | Candidat | Gain | IC à 95 % du gain |
|---|---:|---:|---:|---:|---:|
| Prix fermes | 1 206 | 2,01020 | 2,01020 | 0 | [0 à 0] |
| Négociables | 3 794 | 3,70163 | 3,58621 | 0,11542 | [0,05983 à 0,17305] |
| Professionnels | 1 435 | 3,57231 | 3,44782 | 0,12448 | [0,02311 à 0,23712] |
| Particuliers | 2 359 | 3,78030 | 3,67039 | 0,10991 | [0,04796 à 0,17606] |
| Anciens, km connus | 950 | 4,55842 | 4,21786 | 0,34056 | [0,19542 à 0,48897] |
| Anciens, km absents | 492 | 6,74501 | 6,81163 | −0,06662 | [−0,24862 à 0,12710] |
| Récents, km connus | 2 210 | 2,58887 | 2,51758 | 0,07129 | [0,02297 à 0,12171] |
| Récents, km absents | 142 | 4,74322 | 4,81643 | −0,07322 | [−0,32705 à 0,17084] |

[Mesures complètes](mesures.csv) · [Synthèse](synthese.csv) · [Durées en secondes](durees.csv) · [Contrôles et empreintes](audit.json)

Le pli 0 désigne le regroupement de tous les plis d’une partition. Les intervalles percentiles reposent sur 2 000 rééchantillonnages appariés de vendeurs, stratifiés par type dans chaque segment, graine 91. Pour la moyenne, on moyenne les deux pertes absolues de chaque ligne avant de rééchantillonner. Aucun double comptage des observations. Les intervalles sont conditionnels aux prédictions obtenues. Ils ne couvrent ni la variabilité du réentraînement ni la sélection passée ni un changement de distribution. Les segments sont exploratoires, sans correction des comparaisons multiples.

## Audit et reproduction

Les quatre sources du candidat, cinq modules du kit et train.csv ont été contrôlés par SHA-256 avant et après les calculs. Les versions de Python, scikit-learn, LightGBM, pandas et NumPy correspondent à la campagne d’origine. Les fonctions gelées sont appelées directement. Seules les graines des partitions changent. Les fonctions d’origine calculent également leurs sorties historiques intermédiaires, ignorées pour la décision.

Pour chacun des dix plis, les valeurs de discount des 1 000 lignes externes ont été remplacées par des valeurs manquantes en mémoire avant tout ajustement des deux pipelines. Les indices d’apprentissage et de validation sont disjoints, avec couverture unique. Le prix net est une cible auxiliaire sur les lignes d’apprentissage. Ridge ajuste le vocabulaire et ses coefficients sur chaque sous-ensemble autorisé, puis prédit les lignes exclues. Le prétraitement, les écarts au marché et la régression de base sont recalculés à l’intérieur des trois plis de correction. Les variables directes excluent id, discount et n_messages. La prédiction des prix fermes reste nulle.

Le premier pli de chaque partition a été rejoué dans un processus neuf avec les remises externes visibles. Écart absolu maximal nul sur les 2 000 prédictions par recette. Aucune fuite de cible détectée dans le chemin évalué. Cette vérification ne constitue pas une preuve universelle. Les dix plis ont pris 389 et 383 secondes cumulées par partition, exécutées en parallèle, plus 108 et 107 secondes pour les contrôles.

L’archive contient les sources, les résultats et les prédictions hors pli, sans données brutes ni modèle final ajusté sur l’intégralité du train. Chaque NPZ contient idx, strict et decote_net dans l’ordre indiqué par idx, à partir de zéro dans le train officiel. Pour reproduire, extraire dans un dossier neuf, y fournir le fichier officiel data/train.csv de même empreinte, utiliser le même environnement et déplacer les sorties P3 archivées hors du dossier de calcul avant de relancer. Les scripts sautent les NPZ existants. Les contrôles replay refusent d’écraser les fichiers JSON existants.

```text
python -B -m research.confirmation_p3.confirmer 731
python -B -m research.confirmation_p3.confirmer 1907
python -B -m research.confirmation_p3.confirmer 731 replay
python -B -m research.confirmation_p3.confirmer 1907 replay
python -B -m research.confirmation_p3.mesures
```

## Prochaine campagne, sans entraînement à ce stade

Pour les 492 annonces anciennes négociables sans kilométrage, le gain vaut +0,11567 sur 731 et −0,24892 sur 1907. Il serait prématuré de remplacer le candidat sur ce segment à partir de ces résultats. Ce groupe contribue environ 0,670 point à la MAE. Pour franchir 3,00 en agissant uniquement ici, il faudrait gagner environ 2,10 points par annonce du groupe. Les hypothèses suivantes s’appuient sur les [diagnostics P2](diagnostic_P2.csv). Réserver de nouveaux découpages pour les travaux ultérieurs.

1. **Incertitude de la décote en l’absence de km.** Le modèle actuel ajoute un indicateur d’absence et une interaction avec l’année. Comparer une valorisation construite sans km sur tous les véhicules à une valorisation intégrant plusieurs quantiles de kilométrage compatibles avec les autres champs officiels. Mesurer le désaccord et la dispersion des prix nets. Tester la sensibilité à une absence non aléatoire et abandonner si le gain existe seulement sur des km masqués artificiellement.
2. **Régimes de négociation selon le vendeur.** En P2, 44,6 % des 168 annonces professionnelles concernées ont une remise ≤ 0,3 %, contre 13,0 % des 324 annonces privées. Pourtant, 27,4 % des premières atteignent au moins 15 %. Étudier une correction de la médiane avec partage partiel entre vendeurs, à partir de résidus hors pli. Tester la stabilité en retirant les plus gros vendeurs. Éviter de répéter la classification par seuils globale déjà décevante.
3. **Information manquante sur la version.** La MAE P2 vaut 7,28 quand la version manque, contre 6,42 quand elle est présente. Comparer à année, type de vendeur et gamme de prix similaires. Tester une référence hiérarchique fondée sur les seuls modèles, puissances et autres caractéristiques fournis. Écarter cette piste si le contraste disparaît après contrôle de la composition des groupes.

Pour chaque hypothèse, mesurer simultanément le gain local apparié, sa contribution à la MAE totale et les éventuelles pertes sur les véhicules à kilométrage connu. Les données du professeur restent l’unique source autorisée.
