# P102 — Ruptures spatiales, empreinte technique, effets hiérarchiques et arbres distributionnels

## Verdict

P101 est terminé : 70/70 exécutions famille × pli. P102 explore quatre nouvelles familles au lieu de répéter les mélanges historiques.

Le candidat exploratoire P102 atteint **2.6560833209** contre **2.6633396620** pour P100 (gain 0.00725634, soit 0.272 %). 8/10 plis gagnés, gains de 0.00900933 et 0.00550335 par seed. Bootstrap apparié vendeur après moyenne par annonce unique sur deux seeds, 5 000 tirages : **[-0.003002 ; +0.017505]**. Après la fin de toutes les expériences, une combinaison élargie P102 PLUS atteint **2.6529497951** (gain 0.01038987, soit 0.390 %, 9/10 plis, gains par seed 0.01089638 et 0.00988336 ; IC [-0.002421 ; 0.023052]). Le signe du gain n'est pas établi. P100 demeure la référence conseillée. Aucun saut majeur (objectif 0.10) ni soumission Kaggle.

## Hypothèses testées

- **P101 terminé** : meilleur complément global joint_zone à 10 %, gain 0.002279. Un champ gaussien conjoint à 30 % chez les professionnels négociables gagne 0.004275. L'expert latent4 à 20 % chez les véhicules âgés avec km connu complète ce gain. Le résultat du champ pondéré targetfield ne se reproduit pas sur les deux seeds à poids 20 %. L'audit raw-only est négatif pour le champ conjoint.
- **Boundary** : 9 variantes dont calibration contextuelle témoin. Coupures obliques (16 orientations) et radiales par ville, partagées sur les seuils CDF et modulées éventuellement par régime observable. Recherche selon gradient de vraisemblance cumulée et shrinkage ; positions et quantiles appris sur référence. Meilleur mélange global à 10 % : 2.662812 (gain 0.000527, 6/10). Aucun saut.
- **Fingerprint** : 9 variantes ; ablation base / équipements / empreinte complète, LAD et CDF. Les 16 options sont modélisées conditionnellement au contexte par régression logistique. Résidus, axes PCA, log-vraisemblance, anomalies de puissance fiscale/cylindrée/version, divergences face aux caractéristiques habituelles make-model / version / année. Crossfit en 4 GroupKFold par vendeur ; construction sans discount. Le meilleur global à 10 % gagne 0.000795, contre perte 0.000593 pour le témoin LAD relatif. Chez privés négociables km connu, 10 % de l'empreinte gagne 0.001338 sur 10/10 plis ; anciens km connu, 30 % gagne 0.002206 (8/10). Le PCA par sous-pli a des signes standardisés mais les axes proches peuvent permuter ; aucune identification du véritable état du véhicule.
- **Hierarchical** : 6 variantes ; regroupements croisés make/model/trim, caractéristiques, âge, km absent, régime et ville. Effets régularisés dans une LAD directe ou CDF cumulative. Catégories rares non individualisées ; aucun identifiant prédicteur. Meilleur mélange global 10 % LAD régularisation .004 : gain 0.001384 (7/10). Chez privés négociables km connu +10 % : gain 0.002686, 8/10. Pas de sélection supplémentaire sur la seule base de ce meilleur score rétrospectif.
- **Jointtree** : quatre configurations, trois budgets (50/100/180 arbres), deux choix de gate (24 variantes). Arbres peu profonds sur les trois gradients d'une vraisemblance à zéro structurel, sévérité positive censurée à 0.35 et échelle conditionnelle. Les feuilles Newton mettent à jour séparément la gate, la moyenne latente et la log-échelle. Shrinkage, pénalités et clipping. Le seuil de censure est une hypothèse statistique et non une preuve du DGP. Meilleur mélange global à 10 %, MAE 2.664900 (perte 0.001560). Chez les 134 anciens dealers négociables avec km connu, expert raw/depth3/180 arbres à 30 %, gain global 0.003109 (8/10, deux seeds positives). Segment sélectionné a posteriori.
- **Groupcheck** : ablation raw-only à modèle HGB identique, sur la partition de l'audit P101 (4103 références, 897 requêtes, aucun vendeur en commun). MAE raw 3.749045, raw + fingerprint 3.795564, mélange à 25 % 3.751183. L'empreinte ne gagne pas dans ce contrôle. Le score brut n'est PAS comparable à P100 ; même ensemble de labels historiquement utilisé, sans features supervisées historiques.

## Règle exploratoire, non recommandée comme remplacement confirmé

Pour p=P100, j=joint_gauss, l=latent4, e=fingerprint_lad_relative :

p + 0.30×I(dealer négociable)×(j-p) + 0.20×I(âge≥12 et km connu)×(l-p) + 0.10×I(particulier négociable km connu)×(e-p).

Combinaison sélectionnée sur les mêmes OOF réutilisées avant la fin de jointtree, sans cibles test ni score public. Les masques peuvent se chevaucher, poids totaux ≤0.50. Aucune nouvelle correction directe des privés flexibles sans km.

La variante P102 PLUS ajoute deux termes au même p de référence :

- 0.10 × I(particulier négociable km connu) × (expert hierarchical LAD .004 − p).
- 0.30 × I(dealer négociable, âge≥12, km connu) × (expert jointtree raw depth3 180 − p).

Poids totaux ≤0.80. Un ajout uniquement de jointtree donne 2.655452 ; un ajout uniquement de hierarchical donne 2.653581. PLUS a le meilleur score des quatre combinaisons explicites testées mais son IC reste compatible avec une perte. Ce ne sont pas quatre essais indépendants : choix possibles examinés sur les mêmes scores. PLUS n'est pas une recommandation de soumission.

| Segment | n unique | MAE P100 | MAE P102 |
|---|---:|---:|---:|
| Ensemble | 5000 | 2.663340 | 2.656083 |
| Prix ferme | 1206 | 1.880899 | 1.875931 |
| Dealers négociables | 1435 | 2.964186 | 2.946554 |
| Particuliers négociables km connu | 1949 | 2.408423 | 2.405864 |
| Particuliers négociables km absent | 410 | 5.123683 | 5.123683 |
| Âgés avec km connu | 471 | 4.033416 | 4.010363 |
| Union âge>=12 ou km absent | 1287 | 4.692257 | 4.683069 |

L'union cible concentre 45.35 % de la perte P100 pour 25.74 % des annonces. Il faudrait réduire localement son MAE de 0.389 pour gagner 0.10 globalement (1.165 pour gagner 0.30), loin des 0.00919 mesurés. Le gisement est réel, mais les signaux actuels ne le captent pas.

## Contrôle et limites

**Oracle descriptif** : parmi 93 prédictions candidates par ligne (P100 et les 92 variantes des deux campagnes), choisir a posteriori le meilleur expert en connaissant la cible produirait 1.077969 ; autoriser toute combinaison convexe en connaissant la cible donnerait 1.031558. Ces chiffres sont impossibles à utiliser à l'inférence et ne démontrent pas un potentiel réalisable. Ils disent seulement que les désaccords entre experts sont importants. Pour 27.96 % des lignes, la cible est hors de l'enveloppe des prédictions ; même un mélange choisi avec la vraie cible conserve 38.73 % de la perte P100. L'oracle n'est jamais utilisé pour produire le test.

Le CSV exploratoire contient 3 000 identifiants exacts dans le bon ordre, valeurs finies entre 0 et 31.440398, 2 021 prédictions modifiées, déplacement absolu moyen de 0.136528. Vérification du routage à 7.11e-15 ; SHA256 dans le JSON d'intégrité. Le contrôle ne prouve pas une reconstruction historique complète ni la parité d'entraînement intégrale. Les optimisations finales joint_gauss et latent4 atteignent leur limite de 1000 et 220 itérations. Aucun résultat public ou privé nouveau.

Les 10 plis ont les mêmes 5 000 lignes répétées sous deux seeds ; les références externes historiques ne sont pas toutes seller-disjoint. Les bases P95–P100 et le proxy de P100 héritent de dépendances internes ; la MAE proxy est souvent proche de 2.98, contre 2.66 du vrai P100. Les corrections autour du proxy ne reproduisent pas exactement le problème au test. Les groupes et le bootstrap n'annulent pas la sélection sur les mêmes OOF. Pas de cibles test, pas de données externes, n_messages exclu ; id uniquement alignement et seller_id seulement groupes/exclusions.

## Prochaine priorité P103

Ne pas lancer une nouvelle grille de poids sans nouvelle information. Un blocage est l'écart entre l'ancre P100 exacte sur les requêtes et le proxy dans les références. Reconstruire des **prédictions internes strictement imbriquées** de P100 et des seuls spécialistes prometteurs dans chaque référence externe, en contrôlant les tailles d'entraînement et les features. D'abord pilote sur référence préfixée, vérifier l'alignement et quantifier le déplacement de calibration. Étudier ensuite sur ces prédictions, sans oracle à l'inférence, un routeur de risque qui apprend les écarts d'erreur absolue entre experts, avec possibilité explicite de ne pas modifier P100. Exiger un gain stable sur groupes vendeurs hors entraînement, comparer au mélange fixe et stopper si le routeur ne le domine pas. Un véritable test indépendant nécessite des données nouvelles : tous les labels actuels ont été historiquement consultés. Cette piste exige des recalculs conséquents et n'a pas encore été exécutée ; elle ne garantit pas 2.32.


## Contrôle final PLUS

Le CSV PLUS contient 3 000 lignes, 2 021 prédictions modifiées vs P100, déplacement absolu moyen 0.174670, limites 0 et 31.440398. Formule rejouée à 7.105427357601002e-15 ; ordre officiel, finitude, bornes et SHA256 vérifiés. Les valeurs et le bootstrap sont archivés dans le JSON d’intégrité PLUS. L’option PLUS est uniquement exploratoire.
