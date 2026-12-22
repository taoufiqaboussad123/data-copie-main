# P31 · synthèse pédagogique

Nous avons combiné des prédictions déjà calculées. Chaque annonce est évaluée avec une prédiction obtenue sans sa cible d’entraînement. Un mélange peut aider si ses modèles se trompent différemment.

Le meilleur mélange testé obtient 3,09148 contre 3,09992 pour S9. Le gain est faible, varie selon les plis et son intervalle d’incertitude contient zéro. Les deux modèles P29 se ressemblent beaucoup, ce qui limite l’intérêt de les additionner.

P26 choisit aussi un paramètre selon les données d’apprentissage. Sur toutes les données, le choix historique reproduit S8. Son petit avantage observé sur les plis ne garantit donc pas une nouvelle prédiction finale différente de S9.

**Recommandation pour S10 :** conserver S9. Aucun mélange ne franchit les critères fixés. Aucun envoi n’a été effectué. [Bilan complet](BILAN.md).
