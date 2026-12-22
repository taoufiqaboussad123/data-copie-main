# P7 — diagnostic initial et plan proposé

## Périmètre

Cette étape est une revue et un diagnostic statistique léger. Elle ne lance aucun entraînement de candidat, ne prédit pas le test, ne lit aucun identifiant/token Kaggle et n’utilise que `data/train.csv`, `data/test.csv` et les prédictions OOF locales archivées. Les archives officielles et les partitions réservées **8173 et 9029** restent intactes et non consultées. La référence officielle reste `decote_net`, score Kaggle **3,07324**, rang 8; les empreintes du modèle et du CSV sont consignées dans `models/references/kaggle_submission5_decote_net_20261214/reference_manifest.json`.

## Ce que les diagnostics rapides montrent

### Complémentarité des modèles archivés

Les prédictions OOF des protocoles 42 et 2025 ont été réunies ligne par ligne. Elles couvrent le train et permettent une comparaison appariée, mais ne constituent pas une confirmation indépendante pour de nouvelles idées.

| Modèle OOF archivé | MAE protocole 42 | MAE protocole 2025 | Corrélation des résidus avec `decote_net` (42 / 2025) |
|---|---:|---:|---:|
| `decote_net` | 3,17086 | 3,19737 | 1,000 / 1,000 |
| `decote_affiche` | 3,21770 | 3,23794 | 0,975 / 0,974 |
| `net_normalise` | 3,22210 | 3,22328 | 0,952 / 0,947 |
| `physique` | 3,23841 | 3,23835 | 0,953 / 0,946 |
| `transaction` | 3,23319 | 3,26716 | 0,944 / 0,942 |
| `strict` | 3,28628 | 3,31528 | 0,936 / 0,938 |
| `distribution` | 3,32538 | 3,36027 | 0,919 / 0,915 |
| `direct_net` | 10,28666 | 10,36440 | 0,370 / 0,366 |

La meilleure corrélation de résidus parmi les modèles viables reste très élevée. Les recherches d’un poids de mélange sur toutes les prédictions OOF donnent un gain apparent maximal de 0,024 point sur le protocole 42 et de 0,033 sur 2025 (`net_normalise`). Ces gains utilisent les mêmes cibles pour choisir le poids et calculer le score : **ils sont optimistes et ne prouvent pas un gain généralisable**. Le modèle `direct_net`, moins corrélé, a une MAE supérieure à 10 et n’est pas un candidat d’ensemble raisonnable en l’état. Conclusion : ne pas investir dans un nouvel ensemble simple; il faut d’abord trouver une famille qui explique les lignes difficiles autrement.

### Signaux visibles dans les données officielles

- Le train contient 5 000 annonces et 50 prédicteurs plus la cible; le test contient 3 000 annonces. `n_messages` existe comme colonne dans les deux fichiers, mais ses **3 000 valeurs de test sont manquantes**. Il reste donc inutilisable pour les prédictions et doit être exclu, comme dans les références.
- `discount` va de 0 à 39,4 %, a une médiane de 1,5 %; 35,74 % des lignes valent exactement zéro et 10,84 % valent 0,3 %. Toutes les valeurs sont au dixième. Ces régularités ont déjà été étudiées : une nouvelle variante de hurdle/CDF globale serait une répétition.
- Corrélations de rang marginales les plus fortes : `price_firm` −0,450, `seller_n_ads` −0,317, `n_photos` −0,293, `desc_length` −0,220 et `reg_year` −0,177. Ce sont des associations brutes, pas des effets indépendants; le modèle actuel exploite déjà plusieurs de ces colonnes.
- Dans les groupes catégoriels comptant au moins 50 lignes, les médianes de remise vont de 0,3 à 5,7 selon la ville, de 0,0 à 4,8 selon le type de vendeur, et de 0,3 à 4,3 selon l’historique d’entretien. Les écarts entre villes peuvent refléter la composition des véhicules et des vendeurs; ils ne justifient pas seuls un effet géographique.
- Les identifiants `id` sont uniques dans le train et ne montrent pas de tendance monotone avec la cible (corrélation de rang 0,003). Ne pas tenter de les exploiter comme signal.
- Les erreurs OOF moyennes sont systématiquement positives (`discount − prédiction`, environ +1,04 point pour `decote_net`), signe que la longue queue des fortes remises reste sous-estimée. Cette asymétrie est connue des campagnes précédentes; toute nouvelle piste devra expliquer les cas à forte remise, pas simplement recalibrer la moyenne.

### Limites connues de l’architecture actuelle

`decote_net` combine une estimation auxiliaire du prix net via une Ridge sur le logarithme du prix, des modèles LightGBM orientés médiane et une correction de résidus. Cela suppose qu’une valeur nette moyenne ou centrale et quelques variables de gap suffisent à ordonner l’essentiel des négociations. Or le prix de vente, les offres des acheteurs et les échanges réels ne sont pas observés; le résidu garde une forte queue positive et les remises varient beaucoup pour des voitures de caractéristiques proches.

Les campagnes ont déjà testé et écarté, avec résultats archivés : prédiction directe et modèles historiques, modèles de distribution/CDF et hurdle, plusieurs corrections résiduelles, interactions seller/gap/complétude, valeur monétaire de la remise, prix net auxiliaire, kilométrage imputé ou latent, partage Ridge marque/modèle/version, KNN générique et moyennes de pairs, MLP tabulaire/distillation, splines et ensembles simples. P4 a notamment observé un gain kilométrique presque nul et instable (+0,00166 sur deux plis); P6 a mesuré −0,09210 pour la dispersion vendeur et −0,00839 pour la correction seller/gap/complétude. Ces familles ne seront pas relancées sous un autre nom.

## Cinq hypothèses P7 proposées

Les gains indiqués ci-dessous sont des potentiels relatifs, pas des promesses de score. Aucun candidat ci-dessous n’a été entraîné.

| Rang | Hypothèse | Potentiel / faisabilité / coût | Justification empirique et nouveauté | Test minimal proposé |
|---:|---|---|---|---|
| 1 | **Densité de marché et rareté des annonces**, à partir des seuls prédicteurs officiels train/test : nombre de véhicules comparables, distance au plus proche pair et support local dans l’espace marque/modèle/année/prix/ville. | Potentiel **élevé**; faisabilité **élevée**; coût **faible**. | Les modèles actuels exploitent des caractéristiques individuelles, mais une annonce peut être difficile parce qu’elle se trouve hors du support observé. C’est un signal de nouveauté/confiance, distinct d’une moyenne de voisin ou d’une correction vendeur déjà testée. Il faut vérifier d’abord si les erreurs OOF augmentent réellement avec la rareté, avant de créer une variable. | Diagnostic OOF par déciles de distance/densité, sans cible pour construire les voisins; ensuite seulement un écran de deux plis pour un modèle direct avec support local. En validation, chaque requête ne voit que les prédicteurs du pli d’apprentissage, sans cible de validation.
| 2 | **Régression locale directe à distance apprise et bande passante adaptative**, donnant une médiane locale de remise dans un espace véhicule–prix–vendeur, plutôt qu’un KNN à échelle fixe. | Potentiel **élevé**; faisabilité **moyenne**; coût **moyen**. | Un KNN générique a déjà perdu (environ 4,06–4,18), donc il ne faut pas le répéter. La nouveauté est d’apprendre/choisir la géométrie et le rayon dans chaque pli, puis de faire une médiane locale robuste et un repli si le voisinage est peu soutenu. Les répétitions de signatures véhicule (2 651 annonces dans 978 groupes) montrent qu’il existe des voisinages, mais la variabilité des remises signale aussi une limite de prédictibilité. | Vérifier la stabilité des plus proches voisins et la MAE par taille de voisinage; faire un seul écran à petits paramètres. Aucun ajustement de distance sur les plis de confirmation.
| 3 | **Marché géographique à coefficients variables** : modèle direct où les relations prix/âge/vendeur changent progressivement selon latitude, longitude et ville, avec régularisation spatiale. | Potentiel **moyen à élevé**; faisabilité **moyenne**; coût **moyen**. | Les médianes brutes par ville diffèrent nettement (0,3–5,7 %), mais sont confondues par le mélange des annonces. Le modèle utilise des coordonnées; il n’est pas établi qu’il capture une réponse de négociation qui varie localement. La nouveauté est une variation spatiale lissée des coefficients, pas un simple encodage de ville ou une correction globale de résidus. | Vérifier d’abord les effectifs et les résidus OOF par petites cellules géographiques, avec incertitude; tester ensuite une base spatiale peu flexible sur les mêmes plis que `decote_net`.
| 4 | **Forêt distributionnelle conditionnelle** (quantile forest / distribution forest) pour estimer la médiane et la queue conditionnelles à chaque annonce, puis prédire la médiane conditionnelle directement. | Potentiel **moyen**; faisabilité **moyenne**; coût **moyen à élevé**. | Les CDF/hurdle précédents ont modélisé des seuils globaux avec une calibration imparfaite; une forêt distributionnelle apprend une distribution locale par feuilles et interactions. Ce n’est donc pas un nouveau seuil global. Elle doit battre l’HGB médian sur les grosses remises sans sacrifier les zéros. | Vérifier les bibliothèques déjà installées; écran limité à quelques réglages prédéfinis sur deux plis, métrique uniquement MAE. Pas de grille d’hyperparamètres.
| 5 | **Représentation tabulaire auto-supervisée**, apprise uniquement sur les colonnes officielles (masquage/reconstruction de champs) pour rapprocher les versions rares et configurations de véhicules, puis régression à faible capacité. | Potentiel **incertain, moyen**; faisabilité **moyenne**; coût **élevé**. | Les MLP directs et la distillation ont été négatifs, mais ils n’apprenaient pas une représentation préalable par reconstruction des champs. Les libellés `make/model/version` sont très dispersés. La nouveauté est l’objectif de représentation, sans corpus ni modèle préentraîné; le risque de surapprentissage avec 5 000 lignes est important. | Ne poursuivre que si un diagnostic montre que l’embedding regroupe des annonces comparables mieux que l’encodage actuel; apprentissage sans cible et comparaison contre un contrôle linéaire identique. Arrêt rapide en cas d’instabilité entre plis.

## Ordre expérimental proposé — en attente de validation

1. **Audit des prédictions archivées**, déjà fait : confirmer les erreurs corrélées et ne pas construire d’ensemble simple sur les poids OOF optimisés.
2. **Écran sans entraînement** de la piste 1 : rattacher à chaque ligne de validation son support de marché calculé depuis le pli d’apprentissage, puis mesurer la MAE et le résidu par décile de rareté. Vérifier que le signal se répète dans deux partitions de développement inédites.
3. Si le signal est réel, lancer un modèle direct léger intégrant les variables de support; comparer à `decote_net` sur exactement les mêmes plis et conserver les résultats négatifs.
4. Tester ensuite la piste 2; la piste géographique (3) ne passe au calcul qu’après un diagnostic de résidus et de tailles de cellule. Les pistes 4 et 5 viennent seulement après un gain initial crédible, car leur coût est supérieur.
5. Tout candidat doit être comparé sur les mêmes lignes et avec les mêmes graines que la référence de son écran. Utiliser une validation externe imbriquée pour toute représentation supervisée ou apprentissage de distance. Aucun résultat de leaderboard public ne sert à sélectionner un modèle.
6. **Ne pas ouvrir les graines 8173/9029 pendant cette phase de proposition.** Elles ne servent qu’à une confirmation finale si un candidat est d’abord gelé et si l’équipe choisit explicitement d’entamer cette étape.

## Artefacts et reproductibilité

Le script `diagnostics.py` relit les prédictions OOF archivées et les CSV officiels; il n’ajuste aucun prédicteur. Les tableaux produits sont `archived_oof_models.csv`, `archived_oof_blends.csv`, `official_numeric_signal_screen.csv`, `official_category_signal_screen.csv` et `summary.json`. Les mélanges OOF sont expressément exploratoires et doivent être traités comme optimistes.

**Décision proposée :** commencer P7 par l’audit de densité/rareté des voisins, puis tester une régression locale à géométrie adaptative uniquement si l’audit confirme un signal. Aucun entraînement de candidat n’a été effectué dans cette étape et aucun fichier de référence Kaggle n’a été modifié.
