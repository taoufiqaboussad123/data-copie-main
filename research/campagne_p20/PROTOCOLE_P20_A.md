# P20-A — décomposition de l’auxiliaire de valeur nette

**Préenregistrement avant entraînement — 14 décembre 2026, amendé avant tout HGB.** P20-A seulement; l’optimisation des hyperparamètres est reportée. P12, S7, les partitions réservées 8173/9029 et les soumissions existantes restent inchangés. Un contrôle Ridge sans HGB a mesuré l’effet de la tolérance LSQR; l’amendement est archivé dans `ADDENDUM_NUMERIQUE.md`.

## Hypothèse et définition

Avec `P` le prix affiché MAD et `Y` la remise en pourcentage, la cible auxiliaire de S5 est `log(P) + log(1 − Y/100)`. À matrices de conception, partitions de Ridge, alpha, solveur, tolérance et intercept identiques, la linéarité de Ridge implique :

`G_net = log(P) − Ridge[log(P) + log(1 − Y/100)] = A + B`,

où `A = log(P) − Ridge[log(P)]` et `B = −Ridge[log(1 − Y/100)]`.

L’hypothèse testée n’est donc pas une nouvelle information totale, mais si le HGB de remise exploite mieux la valeur et la composante de négociation en les recevant séparément.

## Configurations préfixées

1. **S5 témoin** : `marge_aux = G_net`, exactement la représentation courante.
2. **Ajout B** : `marge_aux = G_net` et nouvelle colonne `aux_B = B`.
3. **A et B séparés** : remplacer `marge_aux` par `aux_A = A` et `aux_B = B`.

Dans toutes les configurations, le prix de marché LightGBM, les autres variables, les transformations, les graines dérivées, les modèles HGB, les paramètres Ridge et le correcteur restent inchangés. P12 est recalculé comme le mélange fixe 50/50 entre S5 témoin et S6 rang 2 sur les mêmes plis.

## Validation et absence de fuite

- Cinq plis externes `KFold(shuffle=True, random_state=170319)`, identiques pour toutes les configurations. Les plis 8173/9029 ne sont pas consultés.
- Dans chaque appel Ridge, les lignes d’apprentissage reçoivent des prédictions issues de sous-plis qui les excluent; les annonces externes sont prédites par les modèles ajustés sur les seuls sous-plis correspondants. `discount` des lignes externes est remplacé par NaN dans les entrées des pipelines.
- Le calcul des auxiliaires est refait dans chacun des sous-plis internes qui produit les prédictions d’apprentissage du correcteur résiduel. Les lignes du pli interne tenu à l’écart n’influencent ni leur cible Ridge, ni leur encodage, ni l’ajustement de leur modèle de remise.
- Aucune modification globale/monkeypatch des modules n’est utilisée. Chaque variante reçoit ses propres copies de matrices et arrays; les prédictions sont enregistrées dans des tableaux indépendants. Les seules données sont les fichiers officiels.
- Le contrôle algébrique compare `G_net` direct à `A+B` pour les prédictions auxiliaires d’apprentissage hors pli et externes, dans les plis principaux et internes. Ridge/LSQR à tolérance 1e−6 est itératif : la première vérification sans HGB a montré un écart maximal de 5,23e−5, attendu entre trois arrêts itératifs différents. On conserve exactement ce solveur et cette tolérance; on rapporte cet écart et on poursuit seulement s’il reste sous 1e−3. La relation est donc une identité mathématique, approchée numériquement par le solveur installé, et non une identité exacte des sorties LSQR.

## Critères et analyses

Comparaison primaire : P12 50/50 recalculé sur la graine 170319. Comparaisons secondaires : chaque variante S5 candidate contre S5 témoin. Les gains sont `MAE(témoin) − MAE(candidat)`.

Un gain est jugé utile si la moyenne OOF dépasse **0,03 point**, est positif dans au moins **4/5 plis**, et si la borne basse d’un IC bootstrap apparié par vendeur est positive. Les deux comparaisons candidates sont corrigées pour multiplicité par IC simultanés max-|t| bootstrap. Aucune sélection ne se fait sur les scores Kaggle ni sur une seule paire de plis. Ces seuils sont des critères de poursuite, pas une garantie de gain.

Seront rapportés : MAE globale et par pli, gains appariés et IC bruts/simultanés, MAE par segments définis avant entraînement (prix ferme/négociable, vendeur, kilométrage manquant/observé, ancien ≤2011/récent), écart et corrélation des prédictions, corrélation et distributions de A/B, pertes par composante et complémentarité (signes des erreurs). La qualité prédictive du prix auxiliaire sera descriptive seulement; elle ne prouve pas la récupération d’une valeur intrinsèque.

## Arrêt et budget

Une seule campagne de cinq plis, plafonnée à 20 minutes. Aucun P20-B/C. Si le délai est dépassé, arrêt propre après la fin du pli courant et rapport des plis complétés; aucune comparaison partielle ne sera présentée comme OOF complète.

## Comptage prévisionnel

Quatre prédicteurs complets (S5 témoin, deux variantes, S6 témoin) × cinq plis externes. Le témoin S5 appelle directement le lanceur historique `run_candidate` afin de garantir sa configuration exacte; les deux nouvelles variantes sont calculées par des fonctions locales sans monkeypatch ni état global muté. Elles partagent uniquement les mêmes données de pli en lecture seule; aucun tableau de prédiction n’est réutilisé entre variantes. Chaque pipeline reproduit ses trois plis de construction des caractéristiques internes du correcteur. Le nombre exact de fits et le temps réel seront consignés après exécution.

## Contrôle d’implémentation

Les corrections méthodologiques de P20-A sont consignées séparément dans `CORRECTIONS_METHODOLOGIQUES.md`; elles ajoutent des vérifications et isolent l’état sans réécrire les artefacts P19.
