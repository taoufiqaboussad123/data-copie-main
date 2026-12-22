# P83-quater — Confirmation interrompue

## Décision

**Confirmation non établie.** Le plafond du superviseur de 850 secondes a été atteint. Quatre plis sur dix sont sauvegardés, les plis 1 et 2 de chaque graine. Les six autres n’ont pas de prédictions complètes. Le critère des huit plis favorables et les gains sur les deux partitions complètes ne sont pas évaluables. S11 reste la référence officielle. Aucun S12 n’a été généré.

## Résultats partiels

| Graine | n | S11 | T3 | T4 | Gain T4 |
|---|---:|---:|---:|---:|---:|
| 84471613 | 2 000 | 2,93080 | 2,91413 | 2,87960 | +0,05120 |
| 84471614 | 2 000 | 2,99471 | 2,97424 | 2,93400 | +0,06071 |

Gains T4 des quatre plis terminés, dans l’ordre des graines puis des plis, +0,03052, +0,07188, +0,05017, +0,07126.

Les intervalles bootstrap vendeur partiels corrigés par Bonferroni sur neuf contrastes sont [0,00010 ; 0,10155] et [0,00373 ; 0,11256] pour T4 contre S11. Le regroupement partiel donne +0,05596 [0,01220 ; 0,09996]. Ces intervalles conditionnent sur les plis terminés et ne remplacent pas les intervalles prévus sur les deux partitions complètes. Les mêmes annonces peuvent apparaître dans les deux graines.

## Méthode et limites

Les paramètres de P83-ter, les graines et les contrastes ont été figés dans le manifeste avant calcul. Les graines 8173/9029 avaient été utilisées par P44, et 460001/460002 par P46. Deux nouvelles graines ont donc été préenregistrées. Les annonces restent communes aux expériences historiques.

Chaque pli sauvegardé reconstruit S11, les distributions P22 et les PIT dans les sous-plis du train externe. La cible externe est masquée avant prédiction. Le voisinage exclut le vendeur courant. Les indices et la formule du mélange ont été contrôlés dans l’analyse partielle. Les résultats par segment et ville sont dans [results_partiels.json](results_partiels.json).

Le premier lot a pris environ 257 s. L’ordonnancement a été modifié pendant le calcul pour tenter de respecter le budget, sans consulter de score. Les travailleurs partagent la même moitié des processeurs accessibles. Le calcul complet n’a pas tenu dans le plafond. Les processus auxiliaires ont été arrêtés. Des fichiers `lock_*.tmp` peuvent subsister après interruption et doivent être vérifiés avant toute reprise.

Une reprise éventuelle devrait conserver les quatre plis et exécuter uniquement les six manquants avec une nouvelle autorisation de budget. Aucune sélection de paramètres sur les résultats partiels n’est justifiée.

## Archives

[Manifeste](MANIFESTE.md) · [Code de calcul](run.py) · [Analyse partielle](analyse_partielle.py) · [Résultats partiels](results_partiels.json). Les prédictions complètes des quatre plis sont dans `fold_*.npz`. Aucun entraînement supplémentaire, aucune soumission ni opération Git.
