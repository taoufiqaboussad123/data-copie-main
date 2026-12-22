# P20-B · variance des partitions internes et correction résiduelle

Préenregistrement du 15 décembre 2026. P12 reste le mélange 50/50 S5/S6. S7 et ses fichiers restent figés. P20-A est clos.

## Question

Le correcteur résiduel améliore-t-il la MAE hors pli et sa prédiction varie-t-elle selon la partition interne ? Une moyenne de correcteurs entraînés avec différentes partitions peut réduire cette variation.

## Protocole

- Cinq plis externes de développement 170319, identiques à P20-A. Réutiliser les prédictions P12 canoniques alignées de P20-A comme témoin. Reproduire S5/S6 canoniques sur le premier pli et vérifier leur parité avant les variantes.
- Dans chaque pli, ajuster une seule fois les deux modèles principaux et leurs auxiliaires historiques. Le mélange 50/50 sans correcteur constitue l’ablation.
- Reconstruire les prédictions internes hors pli nécessaires au correcteur pour trois partitions. La partition historique utilise `170319 + 707 + pli`, les deux autres ajoutent respectivement 100003 et 200006. Les graines des HGB, auxiliaires, ALS et transformations restent celles de P12. Seule la partition des trois sous-plis de négociables du correcteur change.
- Réutiliser le correcteur canonique P20-A sur les plis 2 à 5 après contrôle au pli 1. Le candidat diversifié est la moyenne à poids égaux des trois prédictions corrigées, puis le mélange 50/50 des branches. Les deux variantes de partition sont aussi rapportées séparément.
- Masquer la cible externe avant tout ajustement. Recalculer les auxiliaires de chaque sous-pli interne sur son seul apprentissage. Les prix fermes restent à zéro.
- Évaluer la MAE globale et par pli, les écarts de prédictions et la variance entre partitions, les segments prédéfinis et les différences de pertes appariées. Bootstrap de 5 000 tirages de vendeurs, graine 200320. Intervalles simultanés max-|t| pour les deux comparaisons principales contre P12.
- Seuil de poursuite pour un candidat globalement meilleur, gain ≥ 0,03 point, au moins 4 plis favorables sur 5 et borne basse simultanée positive. Les résultats par segment restent descriptifs.

Budget maximal de calcul de cette campagne 20 minutes. Arrêt et sauvegarde par pli si le budget approche. Aucune donnée externe, aucun modèle préentraîné, aucune partition réservée 8173/9029, aucune soumission ou opération Git.
