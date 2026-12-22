# P13 · Apprendre ensemble la valeur du véhicule et la remise

**Destinataire — Luna High. Statut — plan uniquement, exécution en attente d’autorisation.** La référence locale est le [50/50 de P12](../campagne_p12/BILAN.md), MAE **3,1590342975** sur 5 000 lignes de développement. Le CSV S7 est destiné au test. Il ne sert jamais à l’entraînement ou à la validation.

## Question et première expérience

Une valeur ajustée pour réduire directement l’erreur de remise prédit-elle mieux qu’une valeur figée ajustée sur le prix net ? Commencer par un modèle à indice unique et deux pentes, sans HGB, correction résiduelle, mélange additionnel ni nouveau réseau. Comparer deux variantes sur les mêmes observations.

- **A, témoin** — prix net Ridge hors pli figé et réponse de négociation apprise.
- **B, conjoint** — même point de départ, avec une composante de valeur supplémentaire optimisée simultanément avec la négociation. Si B bat A mais reste derrière le 50/50, le mécanisme mérite d’être documenté et le témoin P12 reste en place.

Le Ridge sert de point d’ancrage commun. Ce premier essai limite volontairement les degrés de liberté de la valeur. Il teste un apprentissage conjoint partiel avant d’envisager une architecture plus lourde.

## Données et séparation

1. Utiliser exclusivement le train officiel. Aucun accès distant, modèle préentraîné, enrichissement automobile, test ou classement public. Exclure id, seller_id, n_messages, discount des entrées directes. Réserver seller_id au diagnostic et au bootstrap. Calculer les transformations sur le seul apprentissage de chaque pli.
2. Reconstituer les cinq plis KFold mélangés, graine 947123. Vérifier les index et numéros de pli contre les deux archives via la logique de [blending.py](../campagne_p12/blending.py). Relire lambda1 de P9 et rank2 de P10, sans les réentraîner. Fixer leur moyenne arithmétique comme référence. Ne jamais injecter ces prédictions dans les variables du modèle.
3. Masquer les cibles externes dans chaque objet consulté avant tout ajustement. Utiliser la normalisation « deux » de [validation.py](../campagne_01/validation.py). Poser p = log(prix normalisé). Appliquer aux prix fermes la règle fixe de zéro et les inclure dans le score global.
4. Dans chaque apprentissage externe, utiliser une seule fois [decote.ridge](../campagne_01/decote.py) avec affiche=False, grp=False, n=5 et seed=947123+100×numéro_du_pli+37 (plis 1 à 5). Conserver les paramètres S5. La cible auxiliaire est log(P × (1 − Y/100)). Le Ridge peut utiliser tous les prix du train externe, y compris fermes. Il exclut chaque ligne de sa propre prédiction interne. Les deux premiers retours sont les écarts logarithmiques g0 pour apprentissage et validation. Déduire v0=p−g0. Pour la validation externe, la moyenne se fait sur les logarithmes. Réutiliser ces tableaux entre A et B. Les seules valeurs auxiliaires OOF globales archivées ne suffisent pas pour construire les entrées internes sans fuite.

## Architecture à implémenter

Sur les négociables du train externe, construire deux blocs disjoints. Imputer chaque variable numérique manquante à la médiane d’apprentissage, puis centrer et réduire les colonnes continues. Centrer les indicateurs binaires sans les réduire. Retirer les colonnes constantes et réappliquer les mêmes paramètres à la validation.

- **X, véhicule** — année, année centrée au carré, log1p(km), indicateur km absent, interaction année centrée × absence de km, log(cylindrée normalisée), puissance fiscale, première main. Pour le carré et l’interaction, centrer l’année avant la construction. Le point de départ Ridge porte déjà l’information de marque et de modèle.
- **Z, annonce** — log1p(nombre de photos), log1p(longueur de description), longueur du titre, log1p(nombre d’annonces vendeur), log1p(ancienneté vendeur en mois), téléphone vérifié. Le type de vendeur s intervient uniquement dans les deux intercepts et pentes. Aucune variable contenant le prix dans X ou Z.

Pour chaque ligne i, définir

$$
v_i=v_{0i}+X_i\delta,\qquad
g_i=p_i-v_i=g_{0i}-X_i\delta,\qquad
u_i=b_{s_i}+k_{s_i}g_i+Z_i\gamma .
$$

La prédiction en points est $m_i=\tau\log(1+\exp(u_i/\tau))$, avec $\tau=0{,}25$. Utiliser numpy.logaddexp pour la stabilité, puis plafonner à 100. Fixer $\delta=0$ pour A. Pour B, apprendre **dans le même appel à l’optimiseur** $\delta,b,k,\gamma$. Le signal de remise agit ainsi sur la valeur même lorsque v0 est figé.

## Fonction objectif, contraintes et régularisation

Minimiser sur les N négociables du train externe la fonction suivante. Les constantes sont des choix initiaux proposés, à figer avant l’essai.

$$
J=\frac1N\sum_i\left[\sqrt{(Y_i-m_i)^2+\epsilon^2}-\epsilon\right]
+0{,}02\,\mathrm{moy}_i[(X_i\delta/0{,}10)^2]
+0{,}005\|\delta/0{,}10\|_2^2
+0{,}005\|\gamma\|_2^2
+0{,}01\sum_s((k_s-20)/20)^2 .
$$

- $\epsilon=0{,}10$ point. Évaluer ensuite en MAE exacte, sans arrondir les prédictions. Toutes les lignes ont le même poids. Aucune surpondération des grandes remises.
- L’unité de valeur est le log-MAD. Le coefficient de p dans g reste +1. Interdire tout intercept dans X et centrer X sur le train négociable pour imposer une correction de valeur moyenne nulle. Interdire le type de vendeur dans X et les doubles intercepts dans Z. Les deux intercepts b absorbent les niveaux de négociation.
- Contraindre $1\leq k_s\leq80$ pour une réponse croissante en prix à véhicule et contexte constants. La pénalité sur $X\delta$ ancre la valeur sur le Ridge historique. Le terme sur les coefficients stabilise les directions colinéaires. Ces contraintes fixent une convention prédictive sans identifier une valeur marchande causale.

## Optimisation économique

Utiliser NumPy et scipy.optimize.minimize, L-BFGS-B, float64, maxiter=150, ftol=1e−9, gtol=1e−6, un seul départ déterministe. Initialiser k à 20, gamma à zéro et b à la médiane par vendeur professionnel ou particulier de Y−20g0. Ajuster A puis initialiser B avec ses paramètres et delta nul. Aucun réglage d’après le pli externe.

Pour le gradient, poser $q_i=(m_i-Y_i)\,\mathrm{expit}(u_i/\tau)/(N\sqrt{(m_i-Y_i)^2+\epsilon^2})$, nul si le plafond est actif. Les gradients de la perte sont $-X^\top(k\odot q)$ pour delta, $Z^\top q$ pour gamma et, par type, les sommes de q et de gq pour b et k. Ajouter les dérivées des pénalités. Vérifier le gradient par différences finies sur quelques lignes internes. Vérifier que B à delta nul reproduit A, et que la remise est monotone à X, Z et v0 constants quand p varie.

Faire du premier pli une vérification technique, sans consulter le gain pour régler la recette. Journaliser le temps, la convergence, les pentes en butée et les quantiles de la correction de valeur. Arrêter sur erreur de séparation, NaN ou non-convergence. Viser moins de 10 minutes pour les cinq plis avec partage du Ridge, estimation à vérifier sur la machine. Si la projection dépasse 15 minutes, présenter le coût avant de poursuivre.

## Évaluation et décision

- Calculer les trois différences de pertes appariées A−B, 50/50−B et 50/50−A. Publier MAE globale pondérée par ligne, MAE par pli, gains et IC à 95 % par bootstrap de 5 000 tirages de vendeurs entiers, graine 120026. Calculer la référence à partir des prédictions non arrondies. Un gain positif favorise le second modèle.
- Examiner négociables par type de vendeur, année ≤ 2011 × absence de km, prix fermes et tranches de la prévision P12 ≤ 8, ]8,15] et > 15. Mesurer les deux proportions Y < m et Y ≤ m pour la calibration médiane, en tenant compte des égalités. La tranche Y ≥ 15 sert uniquement au diagnostic après calcul.
- Poursuivre B si le gain sur le 50/50 atteint 0,03, soit une MAE ≤ 3,1290342975, si au moins quatre plis progressent et si B bat A globalement. Signaler toute borne basse non positive, la dépendance aux gros vendeurs et les reculs sur les km connus. Si A seul progresse, l’effet conjoint reste non établi. Garder tous les résultats, y compris négatifs.
- Écrire les sorties dans un nouveau sous-dossier horodaté de P13 avec configuration, versions, empreintes, indices, prédictions OOF, durées et scores. Aucun CSV de test. Garder 8173 et 9029 intacts jusqu’à confirmation distincte après gel et autorisation. Ne lancer ni P14 ni P15 dans cette étape.
