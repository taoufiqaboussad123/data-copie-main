# P50 · Fragments de version

## Conclusion

Aucune représentation testée ne réduit la MAE globale de S11 avec la règle d'intégration prédéfinie. Conserver S11. Les fragments améliorent légèrement l'estimation du logarithme du prix net, mais ce gain ne se traduit pas en amélioration de la remise. Les résultats restent exploratoires.

## Méthode

Le protocole et le seuil du diagnostic figurent dans [PROTOCOLE.md](PROTOCOLE.md). Les cinq plis de développement 220319 sont alignés sur les OOF S11 archivées. Les vocabulaires et transformations sont ajustés sur le train de chaque pli. Les mots de marque et de modèle sont retirés des fragments. Les variantes ajoutent séparément 64 trigrammes fréquents, 40 termes fréquents ou les extractions techniques et indicateurs de cohérence fixes de P34. Le témoin conserve les variables structurées et la présence et longueur de version.

Une Ridge estime le logarithme du prix net sans prix affiché. Un HGB médian distinct prédit directement la remise des annonces négociables, avec prix affiché. Pour les prix fermes, la prédiction directe est celle de S11. L'intégration exploratoire fixée est S11 + 0,25 × (prédiction directe enrichie − prédiction directe témoin), bornée entre 0 et 100. Ce test ne réentraîne pas l'architecture S11 et ne mesure donc pas l'effet d'une intégration complète dans ses auxiliaires.

## Diagnostic et résultats

Sur les 2 677 versions renseignées en validation, 2 676 contiennent au moins un des trigrammes retenus. Cette couverture ne prouve pas une information prédictive. Voir [diagnostic.json](diagnostic.json).

| Variante | MAE log prix net | MAE remise directe | MAE S11 ajustée | Gain sur S11 | IC 95 % gain |
|---|---:|---:|---:|---:|---|
| Témoin | 0,218785 | 3,702314 | 2,990842 (S11) | — | — |
| Trigrammes | 0,218356 | 3,706025 | 2,991589 | −0,000747 | [−0,004117 ; 0,002517] |
| Termes | 0,218274 | 3,705608 | 2,992482 | −0,001641 | [−0,004807 ; 0,001546] |
| Technique et cohérence | 0,218528 | 3,716936 | 2,994259 | −0,003417 | [−0,007199 ; 0,000111] |

Les intervalles sont des bootstrap appariés par vendeur à 5 000 tirages, non corrigés pour comparaisons multiples. Un gain positif signifie une baisse de MAE. Les gains par pli sont disponibles dans [results.json](results.json). Les trigrammes améliorent deux plis sur cinq, les termes un sur cinq et la variante technique aucun.

Sur les annonces sans kilométrage, les gains ajustés sont respectivement +0,00363, −0,00191 et −0,01263. Sur les véhicules de 12 ans ou plus, négociables et sans kilométrage, ils sont +0,00264, −0,00482 et −0,01679. Ces sous-groupes sont descriptifs et ne justifient pas une sélection. Le détail figure dans [segments.json](segments.json), avec l'ancienneté calculée en 2026.

## Interprétation et limites

Les fragments fournissent un petit signal pour la valorisation logarithmique. La remise négociée dépend aussi du vendeur et du prix affiché. Un meilleur prix net estimé ne garantit pas une meilleure médiane de remise. Les corrections fixes n'améliorent pas S11 globalement. Les intervalles couvrent zéro et les plis ont déjà été utilisés dans d'autres campagnes. Aucune confirmation indépendante ni mesure Kaggle n'a été effectuée.

P4 avait déjà testé les mots dans la Ridge, P34 les attributs techniques, P38 la catégorie version et P40 la couverture des fragments. P50 teste les fragments et termes dans deux modèles directs distincts, mais ne justifie pas de nouvelle architecture sur cette base.

## Reproduction

Depuis la racine, avec l'environnement local, exécuter successivement `python -B -m research.campagne_p50.diagnose`, `python -B -m research.campagne_p50.run` et `python -B -m research.campagne_p50.summarize`. Les OOF alignées et les sorties par pli sont archivées dans `oof_aligned.npz` et `fold_1.npz` à `fold_5.npz`. L'entraînement et les calculs de comparaison ont pris environ 41 secondes, hors diagnostic. Aucun modèle préentraîné, aucune donnée externe, aucune partition réservée ni soumission n'a été utilisé. S11 est inchangé.
