# P20-D · ensemble S5 avec partitions internes diversifiées

Préenregistrement du 15 décembre 2026. P20-C est clos comme expérience défavorable. P12 reste la référence locale et S7 la référence Kaggle.

## Hypothèse

Changer toutes les partitions internes de S5 peut modifier les estimations auxiliaires et les résidus appris. Une moyenne fixe de deux versions peut réduire cette variabilité. La comparaison utilise les mêmes observations externes et les mêmes paramètres.

## Configurations

1. S5 historique, prédictions P20-A alignées.
2. S5 avec partitions internes diversifiées.
3. Moyenne 50/50 des deux S5.
4. P12 historique 50/50 S5/S6, prédictions P20-A alignées.

## Graines et imbrication

- Cinq plis externes KFold 170319, exactement ceux de P20-A.
- Décalage fixé à **1000003** sur les graines de partition internes. Pour le prix de marché externe, la graine KFold historique est `170319 + 100*pli + 37`. Pour les sous-plis du prix, elle est `170319 + 10000*pli + sous_pli`. Pour le Ridge, ajouter 37 à la graine correspondante. Pour les trois plis du correcteur, la graine est `170319 + 707 + pli`. Ajouter le décalage à chacune de ces graines dans la nouvelle version.
- Les graines des estimateurs LightGBM, HGB et du correcteur restent historiques. Les hyperparamètres, variables, formules, ordre des opérations et architecture restent ceux de S5. Les transformations sont ajustées dans chaque apprentissage. Les cibles des lignes externes et des sous-plis de validation sont masquées.
- Sur le premier pli, exécuter le code avec décalage zéro et vérifier sa parité avec S5 P20-A avant de calculer la nouvelle version. Les autres plis réutilisent le témoin archivé.

## Mesures et décision

Rapporter MAE globale et par pli, gains appariés, dispersion des prédictions, corrélation des résidus signés et des pertes, signes opposés et segments prédéfinis. Bootstrap apparié de 5 000 tirages de vendeurs, graine 200322. Les deux candidats sont comparés à S5 et P12 avec des intervalles simultanés max-|t| sur les quatre contrastes. Un candidat destiné à remplacer P12 doit gagner au moins 0,03 point contre P12, sur au moins 4/5 plis, avec une borne basse simultanée positive. Les résultats contre S5 isolent l’effet de la diversification.

## Coût et conservation

Une version S5 sur cinq plis et une reproduction de contrôle sur le premier pli. Les prédictions S5 et P12 existantes évitent de réentraîner les témoins. Durée estimée 4 à 8 minutes, plafond 20 minutes avec sauvegarde par pli. Aucun mélange avec P20-A. Données officielles uniquement, aucune partition réservée 8173/9029, aucune donnée externe ni modèle préentraîné. S7 et P12 restent intacts. Aucune soumission ni opération Git.
