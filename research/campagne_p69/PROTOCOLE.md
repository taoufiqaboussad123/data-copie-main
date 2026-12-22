# P69 — Modèle spatial conjoint, protocole gelé

Sources officielles `data/train.csv` uniquement, sans n_messages ni identifiants
prédictifs. P45 fournit exclusivement le témoin S11 OOF, pli externe KFold
220319. Aucune sortie S11 n’entre dans les modèles. Prix fermes prédits à zéro
dans chaque variante, conformément à P68. Les confirmations restent intactes.

## Modèles

Pour les négociables, estimer conjointement les logits du zéro et de 0,3
conditionnellement à Y>0, puis une normale tronquée de log(Y−0,3) pour la
queue. La vraisemblance intègre les intervalles d’arrondi de largeur 0,1,
tronqués à [0,35 ; 100]. Écart-type variable selon ancienneté (≤2011) et
absence de km. Fonctions additives avec splines quadratiques à quatre nœuds
quantiles distincts, effets catégoriels régularisés, pente du log-prix par
marque–modèle et interactions log-prix × année, année × km. Les unités sont
normalisées selon la convention historique. Pénalité quadratique 5 sur les
coefficients hors intercept, 1 sur les coefficients du champ et 1 sur λ.

**A0** effet de ville sans champ. **A1** champ uniquement sur le logit 0,3.
**Asep** deux champs indépendants pour le logit 0,3 et la moyenne de la queue.
**A2** champ partagé u, +u sur le logit 0,3 et −λu sur la moyenne de la
queue, λ dans [0,5]. Noyau Matérn 3/2, longueur 0,015°, grille 0,01°,
au plus 40 sites par ville choisis par éloignement déterministe. Base de
Nyström centrée par ville sur le train. Le zéro n’a pas de champ.

Optimisation L-BFGS-B, 500 itérations au plus, tolérance relative 1e−9.
Incertitude du champ par Laplace conditionnelle aux autres coefficients,
précision vérifiée définie positive. Intégration à neuf points de
Gauss–Hermite, inversion de la CDF discrète à 0,5. Contrôler normalisation,
monotonie et gradient directionnel avant l’évaluation.

## Déroulement et arrêt

Pilote technique sur une subdivision interne du premier train externe, maximum
8 min. Arrêt si convergence, contrôles ou temps projeté incompatibles. Puis
évaluer le pli externe 1. Poursuivre les quatre autres si A2 gagne au moins
0,03 sur S11 et bat A0 et A1 sur ce pli, avec coût projeté sous 40 min.
Les résultats sur cinq plis restent exploratoires. Comparer A2 à Asep pour
isoler le partage, et vérifier la sensibilité au retrait de chaque ville et
de chaque pli. Si les cinq plis confirment et le budget le permet, un bloc
géographique fixé par cellules de 0,05° sert de test de transfert.

Rapporter MAE globale et par pli, segments anciens, km absents, particuliers,
Brier zéro et 0,3 conditionnel au positif, couverture de médiane, densité de
voisinage et coût. Aucun réglage sur validation externe. CPU limité à la moitié
des processeurs accessibles et un fil BLAS. Budget total 2 400 s.
Pas de copule, soumission ou opération Git.

## Amendement technique avant évaluation externe

Le premier pilote interne a arrêté Asep à 500 itérations sans convergence
(norme du gradient 0,544). A0 et A1 avaient terminé. Aucun score externe
n’avait été calculé. Les sorties initiales restent dans `technical_fit.json`
et `error.json`. Pour reprendre exactement le même pilote, seul le solveur
est modifié à 1 500 itérations, mémoire L-BFGS 30 et tolérance relative 1e−10.
Architecture, pénalités, graines et critères restent inchangés. Le second
passage dispose de 440 s internes et 2 320 s au total, en réservant 30 s au
premier passage. Les nouveaux résultats sont placés dans `v2/`.

Après l’arrêt du pli 1, une reproduction de ce seul pli, sans changement des
paramètres, vérifie la monotonie sur une grille, la normalisation à 100 et
l’inégalité F(m−) ≤ 0,5 ≤ F(m). Elle est enregistrée par `verify.py`.
Les intervalles descriptifs utilisent 5 000 rééchantillonnages de blocs de
0,02°, 0,05° et 0,1°, sans réentraînement. Aucun réglage n’en découle.
