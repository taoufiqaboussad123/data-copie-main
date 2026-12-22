# P77 — Audit des références économiques distributionnelles

## Décision

**Clôturer la piste comme proposition de modèle à ce stade.** Les dispersions
latérales présentent une faible association avec la taille des erreurs, mais
aucun indicateur ne montre une association signée nette après les contrôles.
La dispersion pourrait renseigner sur la difficulté sans améliorer la médiane.
Ce diagnostic ne mesure aucun gain de MAE d'un nouveau modèle. S11 reste la
référence, 2,90427 sur Kaggle et 2,99084 en développement.

## Nouveauté et limites historiques

| Campagne | Déjà réalisé | Ce que P77 peut encore examiner |
|---|---|---|
| [P7](../campagne_p7/BILAN.md) | Nombre et distance des comparables, médiane locale | Dispersion de leurs prix autour de la requête, à support comparable |
| [P23](../campagne_p23/BILAN.md) | Valorisation hiérarchique, dispersion résiduelle, variabilité des ajustements et fiabilité | Forme empirique des deux côtés du prix, distincte de l'incertitude d'un modèle |
| [P30](../campagne_p30/BILAN.md) | Vraisemblance du prix conditionnelle à la classe de remise | Descriptifs des prix affichés et nets reconstruits, sans modèle inverse |
| [P36](../campagne_p36/BILAN.md) | Courbes médianes du prix relatif et interactions avec km absent | Information de forme au-delà des écarts ponctuels A et D |
| [P54](../campagne_p54/BILAN.md) | Distribution locale des remises et transport du rang de S11 | Distribution des prix, avec comparables techniques plutôt que géographiques |
| [P70](../campagne_p70/BILAN.md) | Marges conditionnelles prix/remise, copule des rangs sur un pli | Aucun nouvel ajustement de copule dans P77 |

Le rang de prix avait déjà été examiné dans [P68](../campagne_p68/RAPPORT.md)
sur des groupes techniques stricts. Il sert ici de contrôle historique, avec
une définition de voisinage différente. L'idée de prix conditionnel n'est
donc pas nouvelle. [P75](../campagne_p75/BILAN.md) a également vérifié un ratio
économique sur le segment difficile. [P76](../campagne_p76/BILAN.md) a étudié
le support des comparables. Les écarts latéraux sont l'extension descriptive
de P77, sans prétention d'indépendance vis-à-vis de ces travaux.

## Méthode

Le train officiel de 5 000 lignes et les OOF S11/P45 et A/B/D de P36 sont
alignés par identifiant et par pli 220319. Les 3 794 annonces négociables
sont étudiées. Pour chaque requête, seuls les autres plis et autres vendeurs
sont utilisés. Au moins huit comparables sont requis, à ±3 ans. Replis dans
l'ordre marque–modèle–carburant, marque–carburant–carrosserie, puis
carburant–carrosserie. Les 40 plus proches au maximum sont retenus par une
distance fixe d'année, cylindrée et kilométrage. Le prix de la requête
n'intervient pas dans leur sélection.

Le percentile utilise la moitié du poids des égalités. L'asymétrie vaut
(q90 + q10 − 2 q50)/(q90 − q10) des log-prix. Les distances latérales sont
les moyennes des écarts positifs de chaque côté. Les dispersions latérales
sont les racines des moyennes des écarts au carré, calculées uniquement du
côté concerné, avec zéro pour un côté vide. Cette dernière convention mêle
distance et dispersion et ne mesure pas la variance autour de la moyenne
du côté. Le prix net des références est reconstruit à partir de leur prix
affiché et de leur remise d'apprentissage. Le prix net réel de la requête
n'est jamais utilisé comme variable.

Les corrélations de rang sont centrées dans des cellules fixes de A, D, B,
présence du km et niveau de repli. Les cellules de moins de 20 lignes sont
écartées. A et D sont les écarts aux références ponctuelles historiques, B
représente la composante nette. Il s'agit de contrôles grossiers, avec une
association résiduelle possible à l'intérieur des cellules. Les intervalles
bootstrap par vendeur sont corrigés par Bonferroni sur 16 associations, à
rangs fixés. Les deux dispersions latérales ont été ajoutées après le premier
calcul descriptif. La correction ne couvre pas cette exploration ni les
campagnes précédentes. Les voisinages et apprentissages se recouvrent.

## Résultats

La référence technique stricte couvre 1 594 annonces, avec une médiane de
13 références disponibles. Le premier repli couvre 948 annonces et le
second 1 175. Sur 77 négociables, aucune strate n'atteint huit références.
Les groupes larges peuvent mélanger des véhicules de valeur différente.
Après contrôle des tailles de cellule, 3 192 lignes contribuent aux
associations.

| Indicateur | Corrélation avec résidu signé | IC corrigé | Corrélation avec erreur absolue | IC corrigé |
|---|---:|---|---:|---|
| Percentile affiché | 0,038 | [−0,014 ; 0,084] | −0,004 | [−0,059 ; 0,049] |
| Asymétrie | −0,007 | [−0,061 ; 0,049] | 0,000 | [−0,052 ; 0,050] |
| Distance basse | 0,032 | [−0,023 ; 0,081] | 0,042 | [−0,013 ; 0,095] |
| Distance haute | −0,044 | [−0,091 ; 0,006] | 0,028 | [−0,028 ; 0,083] |
| Dispersion basse | 0,023 | [−0,033 ; 0,074] | 0,072 | [0,017 ; 0,123] |
| Dispersion haute | −0,050 | [−0,098 ; 0,002] | 0,056 | [0,001 ; 0,105] |
| Écart de rang net–affiché | 0,003 | [−0,048 ; 0,054] | 0,037 | [−0,019 ; 0,090] |
| Nombre de références | 0,006 | [−0,047 ; 0,061] | −0,034 | [−0,085 ; 0,017] |

La dispersion basse est associée à l'erreur absolue sur chacun des cinq
plis, de 0,024 à 0,101. La dispersion haute varie de −0,011 à 0,099. Les
corrélations signées restent faibles et les intervalles couvrent zéro.
Le percentile est corrélé à A à 0,396 et à D à 0,475 avant contrôles.
L'écart de rang net–affiché a une médiane de 0,025 et une corrélation
signée conditionnelle de 0,003. La direction de l'écart est en partie
mécanique quand les remises sont positives.

## Interprétation

Un même écart à une référence ponctuelle peut être ordinaire dans un marché
dispersé et exceptionnel dans un marché homogène. La taille du groupe
mesure la disponibilité des comparables, tandis que le percentile situe le
prix dans leur distribution. Les deux restent confondus avec la composition
du groupe et les facteurs non observés. Aucun de ces calculs ne permet de
déduire un surprix causal.

Le faible signal sur la taille de l'erreur pourrait aider à estimer une
incertitude, mais ne prouve pas qu'une correction de la prédiction médiane
soit utile. Une association de rang n'est pas un gain prédictif. Une nouvelle
expérience devrait isoler la dispersion à référence ponctuelle et support
fixés, puis mesurer la MAE dans une validation imbriquée. Au vu de la taille
des associations et de leur caractère post hoc, aucun entraînement n'est
recommandé actuellement. Attendre une décision explicite.

## Reproduction

[Protocole](PROTOCOLE.md) · [Script](diagnostic.py) ·
[Résultats détaillés](results.json).

Depuis la racine, exécuter
`.venv-windows\\Scripts\\python.exe -B -X utf8 research/campagne_p77/diagnostic.py`.
Le calcul final a pris
environ 6,6 secondes hors démarrage. Le script vérifie l'empreinte du train et
l'alignement OOF. Aucun entraînement, aucune donnée externe, aucune opération
Git ni soumission. S11 et les partitions de confirmation sont préservés.
