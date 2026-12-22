# P63 · architectures directes proposées

Statut · plan uniquement, aucun entraînement autorisé. Référence S11, 2,90427 sur Kaggle et 2,99084 sur les plis de développement 220319. Les graines 8173 et 9029 restent réservées.

## Question scientifique

S11 combine une estimation économique, des arbres et un voisinage géographique supervisé. Une autre approche apprendrait une représentation commune des interactions entre caractéristiques, directement à partir des annonces. Avec 5 000 lignes, une forte capacité peut mémoriser les observations. Aucun résultat ne permet de prévoir un score de 2,50.

## 1 · Attention sur les variables, petit réseau tabulaire

Pour chaque variable catégorielle, apprendre un vecteur d’embedding. Pour une variable numérique standardisée, apprendre une projection affine. Ajouter une représentation explicite des valeurs manquantes. Une couche d’attention calcule `softmax(QKᵀ/√d) V` sur les jetons des variables. Une tête produit `ŷ = fθ(X)` en points de remise. Minimiser `moyenne |Y − ŷ|` sur le train.

Le modèle apprend les interactions propres à chaque annonce. P8 avait examiné des MLP et une distillation, puis testé forêt quantile et ratio semi-paramétrique. P42 avait évoqué l’attention sans l’entraîner. Cette proposition teste des interactions dépendantes de la ligne, avec embeddings appris de zéro. Elle n’apporte aucune information absente des CSV et ne reproduit pas le voisinage supervisé de S11.

Point de départ proposé · dimension 32, une couche, quatre têtes, dropout 0,15, arrêt anticipé interne. Regrouper les modalités rares sur le train et prévoir une modalité inconnue. Risques · surapprentissage, interactions difficiles à identifier et coût du rétrocalcul. Potentiel scientifique intéressant, gain incertain.

## 2 · Réseau à croisements explicites et valorisation auxiliaire masquée

Encoder les caractéristiques en `x₀`, puis apprendre des croisements de faible rang, `xₗ₊₁ = xₗ + x₀ ⊙ (UₗVₗᵀxₗ + bₗ)`. Une tête prédit la remise avec une perte absolue. Une seconde tête estime `log(P)` depuis une vue privée du prix affiché et de toutes ses variables dérivées. Les deux vues partagent des paramètres et sont entraînées conjointement avec `L = MAE(Y, ŷ) + λ Huber(log(P), p̂)`. Fixer λ et l’échelle du prix sur le train interne avant évaluation externe. La tête de prix ne voit jamais sa propre cible dans ses entrées.

P13/P13-bis a déjà appris conjointement une valeur ancrée sur le Ridge et un mécanisme de négociation, avec une MAE de 3,71889 sur le premier pli contre 3,24467 pour P12. P10 avait testé des facteurs de rang 2 sur le prix net. Ici, les croisements neuronaux sont appris de bout en bout et la tâche auxiliaire porte sur le prix affiché masqué. Ce prix reste un proxy économique, sans identification d’une valeur intrinsèque. L’ablation sans tâche auxiliaire est indispensable pour attribuer un éventuel gain. Point de départ proposé · deux couches croisées de rang 8, représentation de dimension 32, une tête de faible capacité. Potentiel incertain, coût inférieur à une attention comparable en principe.

## Protocole proposé après autorisation

1. Vérifier l’empreinte du train et les OOF S11 de P45. Exclure `n_messages`, `id`, la cible et tout dérivé interdit. Utiliser uniquement les CSV officiels. Apprendre vocabulaire, normalisation et imputation sur le train de chaque pli. Les données de validation ne servent à aucune sélection.
2. Pilote de coût et de convergence sur un sous-pli interne. Si les ressources le permettent, comparer les architectures sans mélange ni correction sur les cinq plis 220319. Préfixer capacité et perte. Choisir l’époque uniquement sur un sous-pli interne, puis réentraîner sur le train externe. Les plis déjà explorés restent exploratoires.
3. Évaluer MAE globale et par pli, segments prix ferme/négociable, anciens sans km, dispersion et bootstrap apparié par vendeur. Comparer à S11 sur les mêmes lignes. Une amélioration régulière avec intervalle favorable mérite confirmation ultérieure. Ne pas consulter 8173 ou 9029. Envisager une vérification groupée par vendeur si autorisée et budgétée.
4. Pour la seconde architecture, comparer la même architecture avec et sans perte auxiliaire. Toute sélection de λ ou d’époque doit rester interne. Aucun modèle préentraîné, aucune donnée externe, aucun envoi ni opération Git.

## Coût et faisabilité

Les durées sont des estimations d’ingénierie non mesurées. Un pilote CPU de 2 à 5 minutes par architecture permettrait de décider. Pour cinq plis avec sélection interne et réentraînement, prévoir environ 10 à 60 minutes par architecture, davantage si le rétrocalcul est réalisé en NumPy. Ajuster le budget après le pilote. Sur l’environnement Python inspecté, PyTorch, TensorFlow et JAX sont absents. Une implémentation locale avec NumPy/SciPy demanderait du développement et des contrôles de gradient. Aucune installation ni exécution neuronale n’a été effectuée.

Priorité proposée · attention en premier pour tester les interactions conditionnelles, puis croisements avec tâche auxiliaire si le pilote et le budget le justifient. Le coût et le risque de surapprentissage peuvent rendre les deux pistes peu adaptées à cet échantillon.
