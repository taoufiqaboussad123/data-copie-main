# P19 — composante du prix affiché associée au kilométrage absent

**Préenregistrement — 14 décembre 2026, avant tout entraînement P19.** P18 est clos et P12 reste la référence à MAE locale 3,15903. P19 n’impute aucun kilométrage.

## Hypothèse et estimand

Le prix affiché peut être associé au fait que le kilométrage ne soit pas renseigné, même à caractéristiques de véhicule observées comparables. On estime une différence conditionnelle en **log-prix affiché**, `δ(X) = E[log(P) | km absent, X] − E[log(P) | km renseigné, X]`. C’est une association prédictive, pas une correction causale; les −11,4 % descriptifs de P16 ne sont ni imposés ni utilisés comme constante.

L’estimateur est une différence de médianes de log(prix MAD normalisé), avec repli hiérarchique. Niveaux, du plus large au plus fin : global; marque; marque-modèle; marque-modèle-année; véhicule exact (marque, modèle, année, cylindrée normalisée, carburant, boîte); véhicule exact plus type de vendeur et statut de prix ferme. Un groupe n’informe son niveau que s’il contient au moins 2 lignes sans km et 3 lignes avec km. Sa différence brute est rétrécie vers l’estimation du niveau parent avec poids `n_eff/(n_eff+8)`, `n_eff=2*n_abs*n_present/(n_abs+n_present)`. Si le niveau global est trop petit, l’effet global vaut zéro. Estimation, seuils et repli sont fixes.

## Trois configurations

- **A — P12 inchangé.** Mélange 50/50 archivé de S5/P9 λ=1 et S6/P10 rang 2; aucune réestimation de référence.
- **B — signal explicite.** Ajouter au prédicteur final une seule variable `km_missing_display_offset_oof`, valant l’estimation `δ(X)` pour km absents et zéro pour km connus. La valorisation auxiliaire reste inchangée.
- **C — valorisation auxiliaire neutralisée.** Ne pas ajouter la variable de B. Ajuster seulement le log-prix net auxiliaire : `logV_neutral = logV − δ(X)`; donc le différentiel auxiliaire transmis au prédicteur devient `log(P) − logV_neutral = marge_aux + δ(X)`. La cible discount, les autres entrées et le reste du pipeline restent inchangés.

B et C sont appliquées aux deux branches S5/S6, puis mélangées à poids fixe 50/50. Elles ne sont jamais combinées entre elles.

## Hors pli et vérification d’information nouvelle

- Mêmes plis aléatoires de développement P12, graine 947123. Pour tout appel `features(fit, apply)`, produire l’estimation de chaque ligne `fit` en la calculant sur les seuls trois sous-plis qui ne contiennent pas cette ligne; l’estimation de `apply` est ajustée sur tout `fit`. Ainsi les features B et les ajustements C dans les plis imbriqués des correcteurs suivent aussi le découpage interne.
- N’utiliser pour δ que les champs d’annonce observés et le prix affiché, jamais `discount` ou `n_messages`. Les paires/groupes d’apprentissage n’incluent que la partition d’apprentissage correspondante. Aucun test, partition réservée, enrichissement ou modèle préentraîné.
- Contrôler si le signal est déjà capturé en rapportant les corrélations OOF de δ avec l’écart de prix de marché et les estimations auxiliaires existantes, séparément parmi les km manquants. Ce diagnostic est secondaire; les comparaisons de MAE restent le critère prédictif.

## Évaluation et critère

Exécuter les variantes B/C sur les cinq plis communs; rapporter MAE globale, gains appariés, cinq gains par pli et IC percentile 95 % par bootstrap vendeur (5 000 tirages, graine 19019). Décrire la couverture et la stabilité (médiane, quartiles et étendue par pli) de δ. Comparer spécifiquement les anciens négociables (année ≤ 2011, km absent), les récents négociables (année > 2011, km absent) et les annonces à km renseigné. Garder aussi les MAE par branches S5 et S6 pour le diagnostic.

Une variante n’est considérée prometteuse que si elle gagne au moins **0,03 point**, gagne sur au moins **4/5 plis** et a un IC vendeur dont la borne basse est supérieure à zéro. Sinon P12 est conservé et aucune expérience suivante n’est lancée.

## Conservation

Écrire les scripts, prédictions et rapports dans `research/campagne_p19/` sans modifier les archives P12, S7, soumissions ou partitions 8173/9029. Aucune soumission Kaggle ni opération Git n’est autorisée.
