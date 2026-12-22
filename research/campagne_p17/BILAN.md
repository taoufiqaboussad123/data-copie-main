# P17 — Séparation du rôle économique de l’historique d’entretien

## Décision

L’hypothèse n’est pas validée. Retirer `service_history` de la valorisation auxiliaire dégrade la MAE pour S5 et S6 séparément; le mélange 50/50 reste lui aussi inférieur à P12. On conserve donc **P12 comme référence**. Aucune confirmation sur les partitions réservées n’est justifiée par ces résultats. P18/P19 ne sont pas lancées.

## Protocole exécuté

Le protocole a été préenregistré dans [PROTOCOLE.md](PROTOCOLE.md) avant les ajustements. Les seules matrices modifiées sont celles de la valorisation auxiliaire S5 et S6 : l’indicatrice `service_history=...` a été retirée. Toutes les caractéristiques et tous les réglages des modèles finaux de remise sont restés inchangés, y compris `service_history`.

Les cinq plis communs, graine 947123, ont été recalculés. Les estimateurs Ridge, encodages, facteurs rang 2, prédictions auxiliaires d’apprentissage et correcteurs restent imbriqués dans les partitions existantes. Le calcul a pris **191 secondes** (3 min 11 s). Le SHA-256 de `train.csv` ainsi que ceux des deux archives OOF de référence ont été vérifiés dans le script. Les OOF P12 archivées reproduisent exactement la MAE de référence, **3,1590343**. Aucun fichier test, aucune partition 8173/9029, donnée externe, modèle préentraîné ou soumission n’a été utilisé.

## Résultats globaux

Le gain est défini comme `MAE(P12) − MAE(candidat)` : une valeur négative signifie une dégradation.

| Variante | MAE OOF | Gain vs P12 | IC 95 % apparié, bootstrap vendeur |
|---|---:|---:|---:|
| P12, mélange S5/S6 50/50 | **3,15903** | — | — |
| P17 S5, auxiliaire sans historique | 3,19519 | −0,03616 | [−0,06036 ; −0,01175] |
| P17 S6, auxiliaire sans historique | 3,19670 | −0,03766 | [−0,06079 ; −0,01443] |
| P17, mélange 50/50 | 3,17441 | −0,01537 | [−0,03463 ; +0,00332] |

Les deux branches isolées sont plus mauvaises de façon cohérente dans les cinq plis. Le mélange P17 ne gagne que le pli 2 (+0,00337) et perd les quatre autres. Son intervalle contient zéro et son gain n’atteint pas le seuil préenregistré de +0,03. La condition de poursuite n’est donc pas satisfaite.

## Résultats par pli

| Pli | P12 | P17 S5 | Gain S5 | P17 S6 | Gain S6 | P17 50/50 | Gain 50/50 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,24467 | 3,28556 | −0,04089 | 3,26905 | −0,02438 | 3,24937 | −0,00470 |
| 2 | 3,12514 | 3,13530 | −0,01016 | 3,14391 | −0,01877 | 3,12177 | +0,00337 |
| 3 | 3,09546 | 3,12616 | −0,03069 | 3,13701 | −0,04155 | 3,11100 | −0,01553 |
| 4 | 3,18197 | 3,25706 | −0,07509 | 3,21457 | −0,03260 | 3,21036 | −0,02839 |
| 5 | 3,14793 | 3,17187 | −0,02394 | 3,21893 | −0,07101 | 3,17955 | −0,03162 |

## Sous-groupes

Le tableau donne la MAE P12 puis celle du mélange P17 et le gain apparié. Les groupes se recouvrent.

| Segment | n | P12 | P17 | Gain |
|---|---:|---:|---:|---:|
| Historique absent | 1 718 | 3,44948 | 3,44199 | +0,00750 |
| Historique « oui » | 2 396 | 2,76769 | 2,80148 | −0,03378 |
| Historique « non » | 886 | 3,65413 | 3,66407 | −0,00994 |
| Professionnels | 2 043 | 2,52625 | 2,54028 | −0,01403 |
| Particuliers | 2 957 | 3,59623 | 3,61253 | −0,01630 |
| Annonces négociables | 3 794 | 3,52421 | 3,54448 | −0,02026 |
| Négociables, sans kilométrage | 634 | 6,16606 | 6,19207 | −0,02601 |
| Anciens négociables, sans kilométrage | 492 | 6,63539 | 6,62670 | +0,00870 |
| Prix fermes | 1 206 | 2,01020 | 2,01020 | 0,00000 |

Le petit gain sur l’historique absent est limité et ne compense pas la détérioration des annonces avec historique « oui », ni les pertes chez les vendeurs professionnels et particuliers. Le gain sur les anciens négociables sans kilométrage (+0,00870) est faible et le groupe reste difficile (MAE 6,63); S6 seul y perd 0,06550. Les prix fermes sont identiques, comme attendu puisque leur prédiction de remise reste fixée à zéro.

L’écart entre les médianes des résidus (remise réelle moins prédiction) pour les historiques « non » et « oui » est nul à la précision calculée, avant et après changement. Le signe secondaire attendu n’est donc pas observé.

## Interprétation et limites

Ces résultats suggèrent que `service_history` apporte une information utile à l’estimation de la valeur nette, particulièrement pour les annonces déclarant un historique positif. L’enlever de la valorisation peut dégrader l’écart prix affiché/prix net dont le modèle final se sert. Le faible gain parmi les valeurs manquantes n’est pas une preuve de meilleure calibration générale.

Les IC sont appariés par vendeur et conditionnels aux prédictions OOF et au découpage choisi; ils ne tiennent pas compte de la sélection répétée des expériences ni de la variabilité d’un nouvel entraînement. Les plis P17 sont les mêmes plis déjà étudiés, et les vendeurs privés ne sont souvent présents qu’une seule fois. Le test ne démontre pas de causalité.

## Artefacts reproductibles

- [run_p17.py](run_p17.py) — ajustements imbriqués et OOF P17.
- [summarize_p17.py](summarize_p17.py) — calcul métrique/bootstrap à partir des OOF sauvegardées, sans entraînement.
- [p17_oof_predictions.npz](p17_oof_predictions.npz) — prédictions alignées par ligne et pli.
- [p17_fold_scores.csv](p17_fold_scores.csv) et [p17_segment_scores.csv](p17_segment_scores.csv) — résultats détaillés.
- [p17_summary_corrected.json](p17_summary_corrected.json) — résumé canonique, avec intervalles corrigés des différences de pertes absolues appariées.

Une première sérialisation du bootstrap a utilisé par erreur les résidus signés au lieu des différences de pertes absolues. Elle a été remplacée par le calcul correct à partir des mêmes prédictions; aucune prédiction ni conclusion modèle n’a changé. Le résumé corrigé est celui à consulter.
