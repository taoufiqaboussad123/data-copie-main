# P63-A · FT-Transformer entraîné de zéro

## État

**Pilote CPU terminé.** PyTorch 2.9.1+cpu a été installé dans `.venv-p63-a` après autorisation. Le téléchargement CUDA est suspendu et ses fichiers partiels sont conservés. Les résultats et limites figurent dans [BILAN.md](BILAN.md).

## Protocole figé

Le pli externe 1 de la graine 220319 contient 1 000 annonces. Les 4 000 autres sont divisées en 3 200 lignes d’ajustement et 800 de validation interne, graine 630017. Le prétraitement est ajusté sur les 3 200 lignes pour sélectionner l’époque par MAE interne. Le réseau est ensuite réinitialisé et réentraîné sur les 4 000 lignes pendant ce nombre d’époques. Le pli externe est évalué une seule fois face aux prédictions S11 de P45.

Les catégories rares et inconnues disposent d’une modalité dédiée, ainsi que les valeurs absentes. Les variables numériques sont imputées, standardisées et accompagnées d’indicateurs de manque. Les statistiques et vocabulaires viennent du train approprié. `n_messages`, ses dérivés, `id`, `seller_id` et `discount` sont exclus des prédicteurs. `seller_id` sert seulement au bootstrap. Le prix et la cylindrée suivent la normalisation historique.

Les embeddings, les projections numériques et le jeton de lecture sont initialisés aléatoirement. Une couche d’attention à quatre têtes, dimension 32, apprend les interactions entre variables. Une tête linéaire minimise l’erreur absolue. AdamW, dropout et arrêt anticipé interne sont fixés dans [config.json](config.json). Les prédictions finales sont bornées à [0,100]. Le temps maximal du pilote est 600 secondes. Une interruption produit un statut incomplet.

Le pilote archive la courbe de perte d’apprentissage et la MAE interne, puis la MAE externe globale et par segment, les prédictions, le bootstrap apparié par vendeur, le prétraitement et les poids. Le bootstrap conditionne sur un seul pli et ne constitue pas une confirmation indépendante. Aucun choix n’est fait à partir de ce pli externe.

## Reproduction du pilote CPU

Depuis la racine, utiliser le Python isolé avec `-B research/campagne_p63_a/pilot.py --run --device cpu`. Le répertoire `pilot_fold1` doit être absent pour éviter tout écrasement. Aucun lancement des quatre autres plis ni de P63-B sans accord. Voir [l’environnement](ENVIRONNEMENT.md).
