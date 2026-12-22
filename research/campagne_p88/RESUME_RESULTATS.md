# P88 — Résumé des résultats

Date : 18 décembre 2026. Aucun envoi Kaggle n’a été effectué.

## Conclusion

T4 reste le meilleur candidat local historique, mais aucun modèle P88 ne l’améliore. Le stacking global et le gate conditionnel n’ont pas de gain assez grand ou assez certain. Le pilote ordinal partagé est nettement moins bon et est rejeté sans retuning. Le score public 2,90427 est distinct des validations OOF; les objectifs 2,80 et 2,70 ne sont pas atteints dans les expériences P88.

## Chiffres clés

| Analyse | Résultat | Interprétation |
|---|---:|---|
| Cible | 5 000 lignes; 1 787 zéros; 542 valeurs à 0,3; 2 671 au-dessus | Aucune valeur entre 0 et 0,3; cible au dixième; max 39,4. |
| P83 T4, seed 84471613 | MAE 2,94481 vs S11 2,99551 | Gain historique +0,05071. |
| P83 T4, seed 84471614 | MAE 2,95445 vs S11 2,99462 | Gain historique +0,04018. |
| Oracle observationnel | 2,45102 / 2,45568 | Irréalisable : choisit l’expert après avoir vu la cible. |
| Mix global optimisé | Gain 0,00018 / 0,00052 vs T4 | Poids ajustés et évalués sur les mêmes OOF; diagnostic optimiste. |
| Gate km absent | Gain 0,01066 / 0,00333 | IC bootstrap vendeur recouvrent zéro; sous le seuil 0,02. |
| Ordinal à seuils partagés | MAE 3,82677 vs T4 2,94481 | Perd sur les 5 plis; gain -0,88196; IC vendeur [-0,99513; -0,77696]. Rejeté. |
| Segment difficile | 492 anciens négociables sans km | Environ 21 % de l’erreur absolue T4; S11 gagne légèrement sur ce seul segment, sans justifier un gate complexe. |

## Décision de recherche

- Garder T4 comme référence locale.
- Arrêter le stacking global et ne pas engager un gate complexe avec les experts actuels.
- Ne pas retuner le pilote ordinal sur les mêmes plis.
- Toute nouvelle campagne doit apporter une hypothèse méthodologique distincte et des prédictions de base imbriquées dans la validation du gate.

## Contenu du ZIP

Le dossier inclut les rapports d’audit, Oracle, erreurs et régression distributionnelle; les résultats CSV/JSON; les configurations et scripts du pilote; ainsi que les matrices OOF utiles à la reproduction. Les données brutes train/test du concours ne sont pas incluses.
