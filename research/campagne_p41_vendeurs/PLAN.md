# P41 · Un seul test de partage partiel, sous réserve d'autorisation

**Décision.** Pas de campagne de graines ni de répétition du décalage médian S8. Si le budget vise seulement des gains de plusieurs dixièmes, arrêter ici. Si l'équipe accepte un test à potentiel modeste, le seul contraste proposé porte sur la probabilité de petite remise des professionnels négociables.

## Hypothèse et motif

Après prise en compte des caractéristiques de l'annonce, certains vendeurs ont une propension à concéder au plus 0,3 % que P22 estime imparfaitement. La fréquence historique brute fait moins bien que P22 sur 1 418 annonces couvertes, Brier 0,275 contre 0,188. À véhicule, prix, cohorte et disponibilité des km comparables, son association avec le signe de l'erreur S9 atteint −0,342 sur 204 observations sélectionnées par leur couverture. Elle tombe à −0,089 quand le seuil historique passe de dix à cinq. Le groupe favorable a été découvert après inspection et ne doit pas devenir une règle de sélection.

Ni la variance de P6, ni les médianes de type de P24, ni la translation des résidus S8 n'ont testé ce contraste strictement imbriqué. L'effet de l'identifiant déjà présent dans P22 peut suffire. Le résultat attendu est incertain.

## Un ajustement par vendeur, sans changer les arbres

Conserver les sorties S8 et la recette P22 partagée. Pour une annonce, L = p₀ + (1−p₀)pₘ est la probabilité P22 de Y ≤ 0,3. Pour chaque professionnel v, utiliser seulement les lignes négociables de l'apprentissage externe, avec des probabilités internes hors pli.

    eᵢ = 1(Yᵢ ≤ 0,3) − Lᵢ interne hors pli
    dᵥ = somme des eᵢ du vendeur / (nᵥ + 20)
    L′ = borner(L + dᵥ, 0, 1)

Il s'agit d'une correction de la fréquence résiduelle rétrécie vers zéro. Le poids de la moyenne vendeur est n/(n+20), soit 20 % à cinq annonces et 50 % à vingt. La force 20 est fixée comme convention prudente avant tout essai. Elle n'est pas estimée à partir du meilleur sous-groupe. Aucun vendeur inconnu ne reçoit de correction. Aucun seuil d'effectif additionnel.

Préserver la proportion du zéro parmi les petites remises. Si 0 < L < 1, prendre p₀′ = L′ × p₀/L et masse minimale = L′ − p₀′. Conserver la distribution de queue P22 ordonnée. Rendre zéro si p₀′ ≥ 0,5, sinon 0,3 si L′ ≥ 0,5, sinon interpoler la queue au rang (0,5−L′)/(1−L′) avec les mêmes bornes que P22. Pour L égal à 0 ou 1, ou sans historique, conserver exactement la sortie brute. Ne pas changer les prédictions fermes ni celles des particuliers.

Le candidat vaut 0,75 S8 + 0,25 P22 modifié, uniquement pour les professionnels négociables. Le témoin est S9 fixe. Aucune autre sortie candidate, aucun ajustement des poids. Pour gagner 0,01 global avec 1 435 lignes potentiellement concernées, le mélange doit gagner 0,03484 sur ce segment. Pour 0,03, il doit gagner 0,10453. Ces valeurs sont des exigences arithmétiques.

## Isolation des cibles

1. Après accord seulement, reprendre les cinq blocs de développement 220319. Contrôler les identifiants et l'empreinte du train avec [audit.py](audit.py). Aucun accès au test ni aux réserves. Masquer la cible de chaque requête. Exclure les messages avant tout calcul de variables.
2. Dans chacun des 4 000 exemples d'apprentissage externe pris ensemble, constituer trois sous-plis mélangés, graine 410100 + numéro de pli externe. Dans chaque sous-train, reconstruire les variables de [P22](../campagne_p22/run.py#L31), y compris prix de marché et Ridge A/B, avec leurs propres sous-plis et leurs conventions de graines. Apprendre seulement les deux têtes binaires partagées, sur toutes les annonces pour p₀ et les positives pour pₘ. Garder le numéro de pli externe comme argument de recette et branch = 1. Calculer les deux probabilités du sous-pli tenu à part.
3. Après couverture complète des 4 000 lignes, calculer les dᵥ sur les professionnels négociables seulement. N'utiliser ni les résidus S9 globaux, ni les probabilités globales de développement comme historiques internes. Le modèle qui les a produits pourrait avoir utilisé des réponses du pli externe. Ne jamais utiliser les observations du fichier descriptif vendeurs_oof.csv pour construire dᵥ.
4. Sur le train externe complet, reproduire P22 partagé et conserver les quantiles hors pli avant inversion. Vérifier la parité de p₀, pₘ et de la médiane brute avec l'archive P22 à 10⁻⁸ près. S8 archivé du même bloc sert seulement au mélange final. Contrôler la reproduction de S9 et l'identité exacte des lignes non concernées. Vérifier qu'une permutation des cibles masquées de requête n'influence aucune entrée ou sortie. Arrêter sur défaut de parité.
5. Ne pas consulter les scores externes avant la fin des cinq blocs. Premier bloc technique chronométré, extrapolation à cinq avec marge de 25 %. Budget futur indicatif de 15 à 35 minutes selon le coût des auxiliaires, plafond proposé de 40 minutes. Si le budget ne suffit pas, résultat incomplet, sans sélection.

## Critères de décision

MAE globale appariée, gain positif si S9 perd davantage que le candidat. Rapporter les cinq gains, le retrait de chaque pli et du premier vendeur, puis le Brier de L sur les professionnels négociables. Ventiler par 0, 1–4, 5–9, 10–24 et 25 références ou plus. Ces segments n'autorisent aucune sélection. Rapporter aussi le nombre de décisions franchissant le seuil 0,5.

Pour ce contraste unique, bootstrap apparié par vendeur entier, 10 000 tirages, graine 410200, pondération par annonce et intervalle percentile à 95 %. Conformément à [P40](../campagne_p40/PLAN.md), 0,03 reste un repère. Proposer une confirmation séparée seulement si le gain est positif sur au moins quatre plis, la borne basse dépasse zéro et le gain reste positif sans le premier vendeur. Sinon conserver S9. Un Brier meilleur sans gain de MAE ne suffit pas. Un résultat incertain ne justifie pas de rechercher un autre seuil sur les mêmes réponses.

Ce test mesure la valeur supplémentaire d'une statistique conditionnelle dans P22, pas la contribution totale du vendeur à S9. Les résultats resteraient exploratoires sur les plis réutilisés. Aucun entraînement n'a été lancé.
