# P85 — Style vendeur et singularité du prix

## Décision

P81-bis est clos selon son bilan existant. P85 est un diagnostic sans entraînement. Le style vendeur de prix n'est pas suffisamment stable pour recommander une correction prédictive. Aucune modification de S11 ou S12.

## Méthode

Train officiel uniquement, 5 000 lignes. Empreinte du train vérifiée. Les identifiants, indices et plis 220319 des archives P45 et P83-ter sont contrôlés. S11 vient de P45, S12 correspond au mélange T4 de P83-ter. Les partitions réservées de confirmation ne sont pas consultées.

Pour chaque pli externe, construire une référence descriptive du log-prix avec les seules annonces du train externe. La moyenne globale est suivie de moyennes lissées marque, marque–modèle, marque–modèle–tranche de quatre années, avec poids préalables 30, 20 et 10. Le vendeur de l'annonce est exclu de tous les niveaux de référence, y compris pour les annonces de l'historique vendeur. Cette référence n'est pas l'estimateur A de S11. La convention de prix inférieur à 1 000 multiplié par 1 000 est reprise des diagnostics précédents.

L'écart est le log-prix moins cette référence. Pour chaque annonce de validation, moyenne, médiane et écart-type du vendeur utilisent uniquement ses annonces dans le train externe. Le rétrécissement de la moyenne utilise n/(n+10) vers la moyenne des autres vendeurs du même type. Sans historique, repli sur ce dernier niveau. L'écart individuel est l'écart de l'annonce moins cette moyenne rétrécie. Les annonces du pli évalué ne servent à aucune référence de ce pli.

## Résultats

| Population | Total | Historique ≥ 1 | ≥ 5 | ≥ 10 | ≥ 25 |
|---|---:|---:|---:|---:|---:|
| Toutes | 5 000 | 2 043 | 1 828 | 1 414 | 887 |
| Négociables | 3 794 | 1 435 | 1 279 | 989 | 613 |
| Anciens négociables sans km | 492 | 168 | 149 | 121 | 77 |

Chez les professionnels négociables avec au moins cinq références, l'écart vendeur brut médian est −0,0185 en log-prix, le quartile supérieur 0,0601 et le quartile inférieur −0,0880. L'écart-type vendeur médian est 0,5913. Le log-prix contient encore de l'hétérogénéité de véhicules et des conventions d'unités imparfaites.

Les corrélations suivantes sont des associations de rang centrées dans des cellules fixées par pli, type, statut, tranche d'écart de prix et absence de km. Elles portent sur les résidus Y − prédiction. Pour la population principale, 1 197 lignes et 98 vendeurs satisfont aussi le minimum de taille des cellules. Les intervalles à 95 % sont obtenus par 3 000 tirages groupés par vendeur, sans correction multiple, à titre exploratoire.

| Variable | S11, corrélation [IC] | S12, corrélation [IC] |
|---|---|---|
| Moyenne rétrécie | 0,035 [−0,027 ; 0,090] | 0,017 [−0,040 ; 0,068] |
| Écart individuel | −0,001 [−0,056 ; 0,055] | −0,0004 [−0,054 ; 0,052] |
| Dispersion vendeur | −0,014 [−0,078 ; 0,050] | −0,002 [−0,064 ; 0,060] |
| Moyenne brute | 0,030 [−0,033 ; 0,088] | 0,013 [−0,045 ; 0,068] |
| Médiane brute | 0,001 [−0,058 ; 0,056] | −0,010 [−0,067 ; 0,043] |

La corrélation S11 de la moyenne rétrécie varie de −0,019 à +0,070 selon le pli. Pour les anciens sans km, seuls 86 exemples de 40 vendeurs restent dans les cellules utilisables pour cette association. Corrélation S11 0,092 [−0,098 ; 0,287], trop incertaine pour conclure.

En séparant les plis 1–2 des plis 3–5 et en exigeant trois annonces de chaque côté, 52 vendeurs sont comparables. La corrélation de Pearson des moyennes vendeur vaut 0,064. Sur cinq rotations de cette séparation, elle varie de −0,116 à +0,064. Le rétrécissement vers zéro ne rend pas cette stabilité convaincante. Les rotations se recouvrent. Les références de prix utilisent des populations d'apprentissage différentes selon le pli.

## Nouveauté et limites

P6 a étudié la dispersion des remises et le contexte vendeur dans un correcteur. P41 a étudié les comportements de remise par identifiant. P76 et P78 ont étudié le prix relatif et les comparables, P79 la concurrence locale. P85 isole descriptivement le niveau de prix du vendeur et l'écart individuel après exclusion du vendeur de la référence. Ce découpage n'est pas une preuve d'une politique causale de fixation des prix.

Les résidus OOF sont utilisés uniquement comme résultats à expliquer. Les corrélations ne démontrent aucun gain de MAE. L'identifiant vendeur peut mélanger des annonces de compositions différentes. La disponibilité des références et la taille des groupes limitent les conclusions. Aucun entraînement supplémentaire, aucune consultation du test, aucune soumission ni opération Git.

[Code](diagnostic.py) · [Stabilité](stabilite.json) · [Code stabilité](stabilite.py) · [Résultats](results.json) · [Variables descriptives OOF](features_oof.npz)
