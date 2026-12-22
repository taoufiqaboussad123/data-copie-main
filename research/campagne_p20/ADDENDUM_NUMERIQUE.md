# Addendum numérique pré-entraînement — P20-A

Avant le premier ajustement HGB, un contrôle limité aux auxiliaires Ridge a comparé `G_net` estimé directement aux composantes `A+B`, sur une partition d’apprentissage et des sous-plis internes. Le plus grand écart absolu mesuré était `5.23e-5`.

La décomposition est exacte pour l’opérateur Ridge mathématique lorsque le design et la pénalité sont identiques. Les appels du pipeline utilisent `Ridge(solver="lsqr", tol=1e-6)`, un solveur itératif. LSQR arrête chaque cible à son propre critère de convergence; l’approximation n’est donc pas strictement linéaire à la précision machine. Modifier la tolérance ou le solveur changerait le protocole fixé et pourrait changer le témoin S5. Ces paramètres restent inchangés.

**Règle amendée avant entraînement prédictif :** consigner le maximum observé pour tous les plis externes et internes, poursuivre seulement si ce maximum est inférieur à `1e-3`, et décrire l’identité comme théorique avec erreur numérique mesurée. Aucun HGB, correcteur résiduel ni modèle de remise n’avait encore été ajusté à l’écriture de cet addendum.
