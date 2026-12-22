# NHXDS · Résultats locaux P0, P1 et P2

**Candidat sélectionné pour confirmation — decote_net.** Sa MAE atteint **3,18923** en moyenne sur les trois protocoles historiques et **3,17557** en validation hybride. La référence stricte atteint respectivement 3,29586 et 3,31779. Le gain historique est de 0,10663 contre la référence stricte et de 0,10458 contre l’ancien meilleur local de 3,29380. Le score public connu reste 3,31446 pour une autre recette. Aucun nouvel entraînement final sur 5 000 lignes ni aucune prédiction du test.

[Tableaux par expérience, pli et segment](bilan/TABLEAUX.md) · [Toutes les mesures par segment et pli](bilan/segments_plis.csv) · [Durées par tâche](bilan/temps_reels.csv) · [Comparaisons appariées](bilan/comparaisons.csv)

## Décision

Un seul candidat passe à l’étape de confirmation. La sélection privilégie la validation hybride, puis vérifie la direction des gains sur les autres protocoles. Les résultats négatifs sont archivés. Les partitions 731 et 1907 restent intactes. Aucun ajustement ultérieur de cette recette ne devra dépendre de leur résultat.

| Protocole | Référence stricte | Décote nette | Gain | IC conditionnel à 95 % du gain | Plis gagnés |
|---|---:|---:|---:|---:|---:|
| Hybride | 3,31779 | 3,17557 | 0,14222 | [0,09399 – 0,19419] | 5/5 |
| KFold 42 | 3,28628 | 3,17086 | 0,11543 | [0,07070 – 0,16530] | 5/5 |
| KFold 2025 | 3,31528 | 3,19737 | 0,11791 | [0,07097 – 0,17035] | 5/5 |
| GroupKFold vendeur | 3,28600 | 3,19946 | 0,08655 | [0,03310 – 0,14061] | 4/5 |

Le pli vendeur 1 recule de 0,02984. Les 20 plis réutilisent les mêmes observations. Le bootstrap apparié rééchantillonne 2 000 fois les vendeurs séparément chez les professionnels et les particuliers. Il maintient les prédictions fixes. Il ignore l’incertitude du réentraînement, la sélection parmi plusieurs variantes et l’éventuel décalage du test. Les intervalles décrivent la stabilité sur cet échantillon. La confirmation indépendante reste nécessaire.

## P0 · Références et validation

Les neuf MAE historiques ont été reproduites à la précision des fichiers archivés. Les scores de plis concordent à l’arrondi près. Voir [reproduction](bilan/reproduction.csv) et [composition des plis](partitions.csv). La correction historique recycle des transformations du pli externe à l’intérieur de l’apprentissage des résidus. La version stricte recalcule ces transformations pour chaque sous-pli. Les deux versions restent séparées.

Les cinq plis hybrides de 1 000 lignes répartissent les annonces de chaque professionnel récurrent entre plis. Ils comptent 408 ou 409 professionnels, tous connus du sous-ensemble d’apprentissage. Tous les particuliers sont inédits. Dans le test, 1 175 des 1 176 annonces professionnelles et aucun des 1 824 particuliers ont un vendeur connu. KFold 42 et 2025 reproduisaient déjà 2 041 annonces professionnelles connues sur 2 043. Le protocole vendeur teste une extrapolation plus sévère. Aucun identifiant d’annonce ne sert à prédire.

## P1 · Vérification des unités

Les formats sont inférés à partir des seuls CSV. Les petits prix, inférieurs à 1 000, sont multipliés par 1 000. Les cylindrées supérieures à 10 sont divisées par 1 000. Ces seuils sont dans les ruptures observées. Les valeurs originales restent dans les données et, pour chaque correction activée, comme colonnes supplémentaires du modèle de remise avec un indicateur du format. Le modèle de prix ne reçoit aucune version du prix comme entrée. Les expressions dérivées utilisent les valeurs normalisées. Le contraste mesure donc la correction et les indicateurs associés ensemble.

- Les 63 et 34 petits prix du train et du test se trouvent chez des particuliers. Après conversion, tous rejoignent la grille de 500. Sur les 43 et 26 lignes ayant au moins deux comparables de même marque, modèle et année dans le train au format ordinaire, toutes se rapprochent de la médiane. Pour les 43 du train, la médiane de l’écart logarithmique absolu passe de 6,889 à 0,104. Les autres cas restent indirectement étayés.
- Les 229 et 118 cylindrées atypiques concernent 23 vendeurs par fichier, sans format mixte. Parmi les textes de version contenant un nombre décimal exploitable, 118/129 et 60/62 concordent à 0,051 près avec la valeur convertie. La détection textuelle est imparfaite. Voir [contrôles](unites.csv).

| Hybride | MAE log du prix affiché | MAE du prix en MAD | MAE remise | Gain remise |
|---|---:|---:|---:|---:|
| Brut | 0,19405 | 28 193 | 3,31779 | 0 |
| Prix | 0,19400 | 28 184 | 3,29353 | 0,02426 |
| Cylindrée | 0,19038 | 27 552 | 3,27123 | 0,04656 |
| Les deux | 0,19025 | 27 499 | 3,26325 | 0,05454 |

La référence de mesure du prix est normalisée pour toutes les variantes. Le prix seul apporte peu au modèle auxiliaire et son gain final tombe à 0,00239 en vendeurs séparés. Les deux corrections améliorent la référence stricte partout. Leur avantage sur la cylindrée seule reste incertain. Les gains peuvent provenir de changements de références et de partitions des arbres sur des annonces ordinaires.

## P2 · Expériences et risques

**Prix net.** Dans les seules lignes d’apprentissage autorisées, le prix net est le prix normalisé multiplié par (1 − remise/100). En prédisant le prix net en MAD, une perte absolue pondérée par l’inverse du prix affiché est proportionnelle à la perte absolue en points de remise avant bornage. Le premier modèle auxiliaire LightGBM utilise cette pondération. La prédiction directe, bornée entre 0 et 100 et fixée à zéro pour les prix fermes, donne 10,42587 en hybride. Une erreur de valorisation du véhicule peut dépasser largement la remise à prédire. Le ratio auxiliaire comme variable donne 3,31707 avant correction des résidus et 3,28230 après. Le risque est la forte influence des prix modestes. Le contrôle avec les deux unités corrigées donne 3,25200 pour le prix affiché contre 3,24764 pour le net à architecture identique.

**Distribution.** Onze classifieurs estiment les probabilités cumulées aux seuils 0, 0,3, 1, 2, 4, 6, 8, 12, 16, 24 et 32, avec borne terminale empirique à 40. Calibration logistique sur prédictions internes, réarrangement monotone puis inversion à 50 %. Les deux premières masses sont explicites. L’interpolation au-delà de 0,3 approxime la distribution. Sur les négociables hybrides, les taux prédits de zéro et de 0,3 sont 19,86 % et 13,37 %, contre 20,35 % et 14,02 % observés. La MAE globale de 3,36176 montre qu’une calibration marginale raisonnable ne suffit pas. Les seuils et les classifieurs séparés limitent la précision locale. [Détails de calibration](bilan/calibration.csv).

**Prix fermes.** Sur 1 206 lignes, 191 remises sont positives. La probabilité calibrée dépasse 50 % une seule fois parmi les quatre évaluations de ces lignes. Cette annonce hybride a une remise réelle nulle. Le correctif conditionnel dégrade la MAE hybride de 0,00006. Conserver zéro. La rareté des cas et l’approximation du quantile positif par type de vendeur limitent la portée du résultat.

**Décote avec partage d’information.** Une régression Ridge régularisée prédit le logarithme du prix à partir des caractéristiques officielles du véhicule. Des termes communs décrivent l’année, le kilométrage et la motorisation. Des effets spécifiques par marque et modèle décrivent les écarts à ces tendances, avec pénalisation des effets peu étayés. Aucune cote, marque annotée, règle métier ou information automobile externe. Le centrage de l’année sur 2010 est une constante numérique. La régression auxiliaire optimise une perte quadratique logarithmique. Le modèle final et la correction des résidus apprennent la médiane des remises en points de pourcentage.

| Comparaison appariée Ridge | Affiché | Net | Gain du net |
|---|---:|---:|---:|
| Hybride | 3,22965 | 3,17557 | 0,05408 |
| KFold 42 | 3,21770 | 3,17086 | 0,04684 |
| KFold 2025 | 3,23794 | 3,19737 | 0,04057 |
| Vendeurs séparés | 3,18610 | 3,19946 | −0,01336 |

L’architecture de décote explique déjà une grande partie du progrès. Le net apporte un gain supplémentaire sur les trois découpages où les vendeurs professionnels sont généralement connus. Sa supériorité sur le prix affiché ne se généralise pas aux vendeurs séparés. Le contraste entre LightGBM et Ridge change aussi la perte, les entrées et la transformation du prix. Seul le contraste affiché/net au sein de chaque paire isole la cible auxiliaire.

## Recette figée et limites

1. Normaliser les deux unités et conserver les originaux. Former l’écart logarithmique au marché appris par LightGBM et les références par modèle de la recette P0.
2. Ajouter l’écart entre log du prix normalisé et log du prix net estimé par Ridge, alpha 1,5. Aucun prix affiché en entrée de Ridge. Les deux auxiliaires produisent des prédictions hors pli pour l’apprentissage et une moyenne des cinq estimateurs pour la validation externe.
3. Apprendre la médiane par HistGradientBoostingRegressor sur les négociables. Pour les résidus, refaire tout le calcul sur trois sous-plis de négociables avec trois plis auxiliaires à l’intérieur de chacun. Les données du sous-pli tenu à l’écart ne participent à aucun ajustement de cette branche. La correction emploie la prédiction de base, l’écart au marché classique, le prix, l’année, l’âge et les variables kilométriques. La nouvelle décote intervient dans la base. Conserver zéro sur les prix fermes.
4. Les valeurs prédites dans les archives decote_*.npz ont pour clé decote_net et idx désigne la position dans train.csv. Les estimations apprises en interne sur moins de lignes et sur les seuls négociables peuvent avoir une dispersion différente au déploiement. Les archives ne constituent pas un modèle final.

Sur les plis hybrides, 0,13285 des 0,14222 point gagnés viennent des négociables avec kilométrage connu. Les annonces anciennes à kilométrage absent conservent une MAE de 6,77287, avec un gain de seulement 0,00721. Les 4 708 lignes sans format atypique gagnent 0,14183 en moyenne. Pour franchir 3,00 à composition constante et prix fermes inchangés, les négociables doivent encore passer de 3,54600 à moins de 3,31463. Une MAE de 2,50 reste non démontrée.

## Périmètre, temps et reproductibilité

Uniquement les CSV officiels du professeur, sans accès réseau, données ou modèles externes, enrichissement automobile, ni utilisation des messages. Le test sert aux contrôles descriptifs. Les paramètres des modèles sont appris sur le train. Cette restriction vaut pour toute future expérience du projet. Les anciennes références et les sources du kit sont conservées. Aucun envoi, commit ou push.

Environ 44 minutes écoulées entre le lancement et la fin des entraînements. La somme des temps de tâches exécutées en concurrence vaut 6 269 secondes, soit 104,5 minutes cumulées. Le budget a été interprété en temps écoulé. Les durées par recette incluent les calculs partagés nécessaires à la recette. Elles ne sont pas additives. La reprise de la décote après une erreur d’affichage a réutilisé le premier pli complet déjà enregistré.

Les modules ci-dessous sont à lancer depuis la racine avec le Python de .venv-windows. Pour un recalcul neuf, copier les scripts seuls dans un nouveau dossier de campagne et adapter le préfixe de module. Les modules d’entraînement sautent les plis déjà présents. Le bilan régénère les tableaux dérivés. Les versions initiales et les empreintes des sources et données sont dans versions.json, les empreintes finales dans bilan/empreintes.json.

```text
python -B -m research.campagne_01.controles
python -B -m research.campagne_01.validation brut 42 2025 seller hybride
python -B -m research.campagne_01.serie
python -B -m research.campagne_01.distribution hybride 42 seller
python -B -m research.campagne_01.complement
python -B -m research.campagne_01.temoin hybride 42 2025 seller
python -B -m research.campagne_01.decote hybride 42 2025 seller
python -B -m research.campagne_01.bilan
python -B -m research.campagne_01.annexe
```

La règle de confirmation proposée reste un gain moyen d’au moins 0,02, favorable sur chaque nouvelle partition, intervalle apparié positif et perte d’au plus 0,01 en vendeurs séparés face à la référence stricte. Les nouvelles partitions ne constituent pas de nouvelles cibles indépendantes.
