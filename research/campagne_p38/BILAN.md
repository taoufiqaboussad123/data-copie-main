# P38 · Comparaison de modèles directs

## Décision

**Conserver S9** à 3,09992 de MAE locale et 3,01505 sur Kaggle. Le meilleur résultat P38 est CatBoost complet avec Z à 3,49061. Il perd 0,39069 point sur les cinq plis. Aucun candidat ne remplit les critères de promotion.

## Contrôle expérimental

Le [protocole](PROTOCOLE.md) croise trois estimateurs, deux représentations et la présence du prix relatif Z. Les variantes sans Z mesurent son apport propre. P24 et P32 utilisaient des auxiliaires économiques appris. P37 utilisait des SVR. Les configurations directes P38 sont distinctes.

Les cinq plis 220319 sont identiques à ceux de S9. Deux plis internes sélectionnent une capacité par famille sur la représentation complète avec Z. Cette capacité reste identique dans les quatre variantes de la famille. Toutes les références de prix, y compris les références hors bloc du train, sont recalculées dans les apprentissages correspondants. Aucune cible de validation ne sert aux transformations.

La base reprend les huit champs P37 et l'indicateur de km absent. Le complet ajoute les champs officiels disponibles hors identifiant d'annonce, cible et messages. Les unités sont normalisées et le log du prix est ajouté. Les catégories, dont vendeur et version, sont regroupées sur le train négociable avec au plus 200 modalités fréquentes par champ. Les trois familles utilisent ces mêmes regroupements avec leur traitement catégoriel natif. Les valeurs numériques manquantes restent natives. Ce regroupement peut perdre de l'information sur les versions rares.

Z centre le log-prix sur la médiane par année, puis sur la médiane du couple marque–modèle s'il compte au moins cinq références. Les années jusqu'à 2002 sont regroupées. Les annonces fermes contribuent aux références de prix. Les prédictions fermes sont fixées à zéro, selon P37.

## Résultats

| Modèle | Base sans Z | Base avec Z | Complet sans Z | Complet avec Z |
|---|---:|---:|---:|---:|
| HGB quantile 0,5 | 3,62147 | 3,52275 | 3,67185 | 3,53750 |
| LightGBM L1 | 3,61416 | 3,52378 | 3,66469 | 3,51534 |
| CatBoost MAE | 3,60157 | 3,50882 | 3,62196 | **3,49061** |

La référence S9 vaut 3,09992. Les valeurs sont des MAE sur 5 000 annonces, prix fermes inclus. La règle zéro coûte environ 0,00172 point global de plus que les sorties historiques S9.

### Effets séparés

- **Prix relatif.** Avec la base, Z gagne 0,09872 pour HGB, 0,09038 pour LightGBM et 0,09276 pour CatBoost. Avec le complet, les gains sont respectivement 0,13435, 0,14936 et 0,13135. Tous sont favorables sur 5/5 plis.
- **Représentation.** Sans Z, le complet perd 0,05038, 0,05053 et 0,02039. Avec Z, il perd 0,01475 pour HGB et gagne 0,00845 pour LightGBM et 0,01820 pour CatBoost. Les intervalles corrigés de ces six contrastes incluent zéro.
- **Modèle.** Sur le complet avec Z, CatBoost gagne 0,04689 sur HGB et 0,02473 sur LightGBM. Les intervalles corrigés sont [−0,01495 ; +0,11201] et [−0,03738 ; +0,09157]. La supériorité de famille reste incertaine.

Le meilleur candidat perd 0,39069 point contre S9, intervalle corrigé [−0,48449 ; −0,29695], 0/5 pli favorable. Ses MAE par pli sont 3,60771, 3,57216, 3,42035, 3,25129 et 3,60154.

Les intervalles bilatéraux utilisent 5 000 tirages appariés de vendeurs entiers, pondérés par annonce, et Bonferroni sur 36 contrastes. Ils conditionnent sur les prédictions obtenues. Les plis ont déjà servi aux campagnes précédentes, ce qui limite la portée confirmatoire.

## Segments et coût

Pour CatBoost complet avec Z, la MAE est de 3,75525 chez les professionnels négociables contre 3,29786 pour S9, et 4,08647 chez les particuliers contre 3,54026. Sans km, elle est de 6,36553 contre 6,08667. Sur les 492 anciens négociables sans km, elle est de 6,87610 contre 6,53854. [Tous les segments](segments.csv).

Le passage repris a pris 184,36 s. Le pilote de 11,8 s avait été conservé après correction d'une erreur d'encodage des colonnes absentes de la représentation réduite. Il est réutilisé dans la sélection interne. Le coût cumulé est d'environ 196 s, sous le plafond de 600 s. Le code du pilote est conservé dans [run_pilot_v1.py](run_pilot_v1.py).

Les capacités retenues sur tous les plis sont 300 itérations HGB, 400 arbres LightGBM et 400 arbres CatBoost. Les appels internes et externes ont coûté environ 39 s, 17 s et 140 s respectivement. La borne haute souvent choisie ne justifie pas à elle seule une nouvelle recherche.

[Résultats et contrastes](results.json) · [OOF alignées](oof_aligned.npz) · [Exécution](run_info.json) · [Code](run.py) · [Analyse](analyze.py).

Aucune donnée externe, aucun modèle préentraîné, aucune soumission ni opération Git. Les partitions 8173 et 9029 restent réservées. Attendre une autorisation avant toute autre campagne.
