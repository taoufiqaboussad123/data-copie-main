# P89 — Rapport final

## Conclusion

Les données démontrent une cible quantifiée au dixième, deux masses ponctuelles importantes et des associations descriptives avec les caractéristiques des annonces. Elles ne révèlent pas de règle génératrice simple exploitable dans les hypothèses testées. La version symbolique corrigée obtient **4,52166 MAE OOF**, contre **2,94481 pour T4** : aucune nouvelle amélioration n'est démontrée.

## Résultats

| Référence / candidat | MAE OOF | Gain T4 – candidat | Décision |
|---|---:|---:|---|
| T4 P83 seed 84471613 | **2,94481** | — | Référence locale |
| T4 P83 seed 84471614 | **2,95445** | — | Sensibilité à la partition; mêmes lignes |
| P89 formule médiane v2 | 4,52166 | -1,57686 | Rejetée, 0/5 plis gagnés |
| Meilleur score public connu | 2,90427 | Non comparable à l'OOF | Aucun tuning leaderboard |

Pour la formule v2, l'IC bootstrap apparié par vendeur du gain est [-1,67049; -1,48255]. Il perd sur les cinq plis et les principaux segments. Alpha atteint sa borne minimale dans chaque pli, sans formule sparse stable. Cette v2 corrige une erreur de comparaison découverte après le pilote v1; elle est donc **exploratoire post-découverte**, non confirmatoire.

## Décisions par axe

- **Processus générateur :** toutes les 5 000 valeurs sont au dixième; 1 787 valent 0, 542 valent 0,3, aucune ne se trouve entre les deux, et 2 671 dépassent 0,3. Les distributions varient selon le caractère ferme, le vendeur, le kilométrage, l'âge, le prix et la ville. Ces associations ne prouvent ni censure, ni règle de négociation, ni générateur synthétique. P84 n'avait pas validé de grille monétaire; P86 ne justifie pas une mixture.
- **Régression symbolique :** la version v1 est invalidée comme comparaison générale parce qu'elle forçait les prix fermes à zéro. La version v2 apprend ce segment; elle perd de 1,44 à 1,74 point par pli. Famille abandonnée.
- **Modèles fondamentaux :** aucun TabPFN/TabICL entraîné. Les instructions historiques locales interdisent les modèles préentraînés; aucune mise à jour des règles n'a été trouvée. Une présence logicielle ne suffit pas à établir l'autorisation.
- **Résidus :** les médianes signées calculées sur T4 OOF sont généralement nulles ou petites et instables entre plis sur les groupes difficiles; les moyennes positives reflètent surtout les queues d’erreur. Aucun correcteur n’est entraîné : une validation propre requiert des prédictions de base imbriquées absentes des artefacts. Les OOF aplaties ne sont pas utilisées pour apprendre une correction.
- **Régimes latents :** pas de nouvelle preuve d'un régime identifiable. Les mixtures P14/P86-bis et l'ordinale P88 ont déjà été rejetées.

## Limites et reproductibilité

Les seeds P83 couvrent les mêmes 5 000 observations. Les plis ont été réutilisés dans les campagnes passées; il n'existe pas de partition de confirmation indépendante identifiée. Le bootstrap est conditionnel aux prédictions fixes. Le test n'a pas de cible. Aucune soumission Kaggle n'a été faite.

Scripts : `discover_target.py`, `symbolic_quantile_pilot_v2.py`. Config et versions : `config.json`, `software_versions.json`. OOF candidate : `symbolic_v2_median_oof.csv`; OOF v1 conservée sous `pilot_v1/`. Résultats par plis et segments dans les CSV correspondants. L'index `INPUT_MANIFEST.json` contient les empreintes des données et des folds d'entrée. Les artefacts historiques ne sont pas modifiés.
