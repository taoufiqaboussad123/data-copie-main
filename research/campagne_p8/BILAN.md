# P8 — prototypes d’architectures prédictives

## Résumé de la décision

Deux prototypes ont été comparés à `decote_net` sur les mêmes plis 1 et 2 de KFold, graine **537031**. Les deux utilisent uniquement les colonnes officielles et chaque transformation est ajustée sur le pli d’apprentissage. Les partitions **8173 et 9029** n’ont pas été utilisées.

| Modèle | Pli 1 MAE | Pli 2 MAE | Moyenne des 2 plis | Écart à `decote_net` |
|---|---:|---:|---:|---:|
| `decote_net` (référence appariée) | 3,13984 | 3,00883 | **3,07433** | — |
| Forêt de régression quantile (QRF) | 3,77140 | 3,34140 | **3,55640** | +0,48207 |
| Rapport économique semi-paramétrique | 3,97991 | 3,53471 | **3,75731** | +0,68297 |

La MAE est plus élevée pour les deux nouveaux modèles sur chacun des plis. Aucun n’est candidat à une confirmation complète. Un petit mélange réglé de façon croisée ne compense pas leur faiblesse. **Conserver la référence Kaggle `decote_net` à 3,07324; le modèle soumis et son CSV n’ont pas été modifiés.** Les MAE de cet écran sont seulement des résultats exploratoires sur deux plis, distincts de la MAE confirmée 3,20607.

## Vérification des répétitions et choix des deux prototypes

- **Distribution discrétisée des remises : non répétée.** Les campagnes antérieures ont déjà estimé des probabilités conditionnelles aux seuils 0, 0,3, 1, 2, 4, 6, 8, 12, 16, 24 et 32 puis inversé la CDF à 50 %. La MAE archivée était d’environ **3,33–3,36**, moins bonne que la référence. En refaire une version multinomiale par classes sous un autre nom ne serait pas suffisamment distinct pour ce budget.
- **Réseau tabulaire avec embeddings : non sélectionné pour cet écran.** Les MLP directs et distillés déjà testés ont produit des MAE autour de **3,58–3,66** dans leurs protocoles, derrière leur référence d’alors. Il n’y a ni PyTorch, TensorFlow, JAX ni bibliothèque d’embeddings tabulaires installée dans l’environnement; l’installation n’était pas justifiée par le budget de 20 minutes. Une MLP one-hot avec un autre nom répéterait l’expérience antérieure, pas un nouveau prototype d’embeddings.
- **QRF : sélectionnée.** Une forêt aléatoire peut fournir une distribution conditionnelle empirique dans les feuilles, au lieu de classer une série de seuils globaux ou d’apprendre une seule médiane par arbres. Cette implémentation était absente des campagnes précédentes et peut exploiter des voisinages différents de LightGBM.
- **Modèle économique semi-paramétrique : sélectionné.** Il prédit directement le log du ratio prix final/prix affiché, `log(1 − discount/100)`, par régression quantile médiane avec fonctions spline pour prix, âge, kilométrage et cylindrée, et effets catégoriels régularisés. C’est distinct de `decote_net`, qui utilise le log du prix net comme cible auxiliaire puis prédit la remise et corrige ses résidus. Des splines sur la remise brute avaient échoué; l’essai P8 vérifie précisément si le ratio économique et sa médiane changent le résultat.
- Le modèle QRF reste une méthode de forêt et le modèle économique comporte des splines; ils ne sont donc pas garantis de gagner. Ces choix maximisent la différence de représentation conditionnelle sous une limite de calcul courte, sans répéter le modèle de seuils.

## Méthodes

### Forêt de régression quantile

Une `RandomForestRegressor` de **250 arbres**, `min_samples_leaf=12` et `max_features=0,5` a été entraînée sur les annonces négociables du pli d’apprentissage. Les catégorielles sont encodées par fréquence minimale et les imputations/encodages sont ajustés dans le pli. Pour chaque annonce évaluée, le poids d’une annonce d’apprentissage est la somme de ses contributions aux feuilles partagées par arbre. La prédiction est la **médiane pondérée des remises dans cette distribution**, pas la moyenne des valeurs des feuilles.

Cette règle fournit une distribution empirique conditionnelle locale, mais les petites feuilles peuvent encore agréger des vendeurs et véhicules très différents. La MAE observée montre que cette recette fixe ne généralise pas aussi bien que la référence.

### Ratio économique semi-paramétrique

Sur les seules annonces négociables du pli d’apprentissage, la cible est transformée en `z = log(1 − discount/100)`. Une régression quantile à 50 % prédit `z`; les prédictions sont reconverties en points de remise par `100 × (1 − exp(z))`. Comme la transformation est monotone, le quantile médian a une interprétation économique directe de ratio de prix. L’estimateur emploie quatre nœuds de spline de degré 2 sur les variables continues et des effets catégoriels avec regroupement des modalités rares. Le modèle optimise la médiane sur l’échelle transformée; la métrique finale reste la MAE en points de pourcentage.

Cette différence de perte et d’échelle peut déplacer l’estimation médiane en petit échantillon; le résultat ne peut pas être interprété comme un gain à partir de la seule justesse du ratio.

## Complémentarité et test d’ensemble hors échantillon

Les corrélations ont été calculées sur les 2 000 prédictions hors pli regroupées :

| Paire | Corrélation des erreurs signées | Corrélation des erreurs absolues | Même signe d’erreur |
|---|---:|---:|---:|
| `decote_net` / QRF | 0,861 | 0,831 | 81,0 % |
| `decote_net` / ratio économique | 0,821 | 0,789 | 81,0 % |
| QRF / ratio économique | 0,944 | 0,924 | 88,4 % |

Les nouvelles familles sont un peu moins corrélées à la référence, mais leurs erreurs restent très proches entre elles et leurs MAE individuelles sont largement pires.

Pour éviter de mesurer le mélange sur les observations qui ont servi à en choisir le poids, les poids ont été choisis sur un pli et évalués sur l’autre, puis l’opération a été inversée. La recherche sur un simplexe grossier de pas 0,1 donne :

| Pli qui règle les poids | Pli évalué | Poids (`decote_net`, QRF, ratio) | MAE du mélange | MAE de la référence sur ce pli | Gain |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | (0,9 ; 0,1 ; 0,0) | 3,16277 | 3,13984 | −0,02293 |
| 1 | 2 | (1,0 ; 0,0 ; 0,0) | 3,00883 | 3,00883 | 0,00000 |

La MAE moyenne du mélange évalué hors pli est **3,08580**, contre **3,07433** pour `decote_net`. Il n’apporte donc aucun gain; le poids choisi sur le pli 2 se dégrade sur le pli 1, et l’autre pli choisit de ne rien ajouter.

## Coût, règles et intégrité

- Les deux plis comprennent 1 000 annonces chacun et sont strictement identiques pour les trois modèles. Les prédictions de `decote_net` sont les comparaisons appariées enregistrées par P7 sur ces partitions.
- Temps mesuré des deux prototypes : **22,9 secondes** (QRF : environ 9,7–9,9 s par pli; modèle économique : environ 1,6–1,7 s par pli). Aucun réglage exhaustif n’a été fait.
- Le protocole ignore `n_messages`, dont les valeurs de test sont toutes manquantes; il ignore aussi les identifiants d’annonce et vendeur en entrée directe. Les prix et cylindrées sont normalisés avec les règles du projet.
- Données officielles uniquement; aucune donnée externe, aucun enrichissement ou modèle préentraîné. Aucun CSV de soumission n’a été généré.
- Aucune soumission Kaggle, aucun commit ni push. Les empreintes du bundle et du CSV de la cinquième soumission concordent toujours avec `models/references/kaggle_submission5_decote_net_20261214/reference_manifest.json`.

## Reproductibilité et artefacts

Depuis la racine du dépôt :

```powershell
.venv-windows\Scripts\python.exe -m research.campagne_p8.run_prototypes
.venv-windows\Scripts\python.exe research\campagne_p8\evaluate_complementarity.py
```

Les résultats par pli sont dans `prototype_fold_scores.csv`; les prédictions appariées dans `prototype_oof_predictions.npz`; les corrélations et les poids d’ensemble hors pli dans `error_complementarity.csv`, `crossfit_ensemble.csv` et `complementarity_summary.json`. La configuration de l’expérience est décrite dans `prototype_run.json`.

## Conclusion

La QRF et le modèle économique ratio sont bien deux méthodes différentes de la correction résiduelle de `decote_net`, mais leurs prototypes n’obtiennent pas de gain. Les prédictions sont partiellement complémentaires, sans amélioration d’ensemble démontrée sur les poids choisis hors pli. La prochaine étape ne devrait pas consister à confirmer ou soumettre ces variantes. La campagne a respecté la limite de calcul et conserve les résultats négatifs pour éviter de les répéter.
