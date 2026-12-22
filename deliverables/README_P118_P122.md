# Checkpoint P118–P122 (20 décembre 2026)

## Décision
P104 TRANSDUCTIVE reste la référence historique recommandée sous réserve des règles de la compétition : OOF 2.62802395, public 2.67968 et 5e d'après l'utilisateur. Leader de la dernière capture 2.32290; différence historique publique .35678. Aucune nouvelle soumission ni nouveau CSV test. P116 pool reste la référence du protocole vendeur-disjoint (OOF 2.975849 sur 5000), qui n'est pas comparable directement au protocole historique.

## Expériences
- P118 : parité expert ordinal P99 exacte, ajout de rang brut P110; P104 intervention gelée +.001636, non robuste.
- P119 : graphe inductif dans P116; pool - .023455 sur 2 plis. Standalone +.022864 non robuste.
- P120 : CDF factorisée avec deux masses et queue; pool - .037031.
- P121 : réponse-space ordinal riche historique; P104 intervention gelée +.003745 non robuste; standalone perd .159147.
- P122 : gate mixture-of-experts conditionnel crossfit au second niveau en plis externes P106; +.002405 non robuste. Constant +.009071 non robuste.
- P121/P104_ERROR_BUDGET.csv : décomposition en 5 populations disjointes, basé sur les 2 seeds entiers.

## Reproduction
Archive incrémentale à extraire à la racine du dépôt contenant les précédents P92–P117 et les données originales, pas un dépôt autonome. Aucun ancien fichier n'est remplacé. Sur les données et dépendances locales existantes (Python + numpy/pandas/scipy/sklearn) :
```powershell
python p118_work/run.py
python p119_work/run.py 1 3
python p120_work/run.py 1 3
python p119_work/summarize.py
python p121_work/run.py
python p121_work/error_budget.py
python p122_work/run.py
```
Chaque rapport décrit les limites. Les CDF pilotes, OOF, scripts et logs sont inclus. Rejouer les scripts peut modifier les résultats de cette campagne; pour une reproduction sans écrasement, travailler sur une copie du dépôt. Aucune garantie de parité flottante sur une installation différente. Le contrôle P83/P91 reste bloqué; on ne prétend pas avoir restauré ces CDF.

## Suite proposée — P123
Les négociables km connu (particuliers et professionnels) représentent 56.62% de l'erreur P104, donc les pistes doivent cibler ces populations en volume. Priorité: reconstruire la prédiction de marché et la remise conditionnelle de manière imbriquée (sous-plis historiques complets pour tous les experts), ou obtenir une nouvelle source de signal autorisée des colonnes officielles. Éviter un nouveau balayage de poids sur les mêmes OOF. Pré-enregistrer deux pilotes, critère >= .03, deux seeds/plis gagnants, IC conditionnel vendeur positif, aucun accès aux cibles test. Une différence >= .10 est l'objectif, pas une promesse. Si aucune information nouvelle ne se trouve dans les variables permises, la performance du leader ne peut pas être garantie. Aucune exploitation du classement public pour obtenir des labels.
