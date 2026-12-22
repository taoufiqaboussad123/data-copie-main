# P71 — Synthèse scientifique rétrospective P0–P70

## Verdict

S11 reste la référence observée, avec **2,90427** de MAE publique et
**2,99084** en développement. Le progrès le mieux étayé après S9 vient
du voisinage géographique adaptatif. Les résultats disponibles ne
permettent pas de promettre une MAE de 2,50.

Cette synthèse exploite les rapports, manifestes et résultats archivés.
Aucun modèle n’a été entraîné et aucune nouvelle mesure Kaggle n’a été faite.
Les nombres ci-dessous sont en points de pourcentage de remise. Un gain
positif signifie MAE du témoin moins MAE du candidat.

## Améliorations étayées

### 1. Unités et valorisation nette auxiliaire

Normaliser les prix et cylindrées évite que les modèles interprètent des
unités différentes comme des écarts économiques. Le prix relatif au marché
apporte une référence conditionnelle au véhicule. Dans `decote_net`, le
Ridge estime log(P × (1 − Y/100)) sur le train, puis le modèle de remise
utilise l’écart au prix net estimé hors pli. Ce prix est reconstruit à
partir de la remise et du prix affiché, sans mesure indépendante de valeur
intrinsèque.

Sur la validation hybride P0–P2, la référence stricte vaut 3,31779,
les deux unités normalisées 3,26325 et la décote Ridge nette 3,17557.
Les ablations ne sont pas toutes additives. P3 confirme `decote_net`
à 3,20607 contre 3,29366 sur deux découpages, gain 0,08758,
IC apparié [0,04469 ; 0,13148]. S5 a obtenu 3,07324 sur Kaggle.
L’information économique est conservée dans les branches de S11.
Les unités, le prix de marché et le prix net interagissent avec les
variables de véhicule. Le score public de S5 ne mesure pas séparément
l’effet causal de chaque transformation.

Sources [P0–P2](../campagne_01/RAPPORT.md),
[tableaux](../campagne_01/bilan/TABLEAUX.md),
[P3](../confirmation_p3/BILAN.md), [Handover](../HANDOVER.md).

### 2. Correction résiduelle et diversification des branches

Le correcteur apprend une partie des erreurs hors pli du modèle principal.
Les branches S5 et S6 diffèrent notamment par la représentation de
valorisation, avec une factorisation de rang 2 pour S6. Leur moyenne réduit
certaines erreurs. P12 obtient 3,15903 contre 3,18937 pour S5 et 3,17869
pour S6 sur 947123. S7, mélange 50/50, obtient 3,05734 sur Kaggle,
contre 3,07324 pour S5. P20-B montre que retirer le correcteur coûte
0,03744 sur 170319, sur cinq plis sur cinq.

P20-A sépare A = log(P) − Ridge[log(P)] et
B = −Ridge[log(1 − Y/100)]. P20-D diversifie toutes les partitions
internes de S5. Le mélange des deux approches dans P21-A obtient
3,15345 contre 3,19155 pour P12 sur 170319, gain 0,03811 sur 5/5 plis,
IC simultané [0,01240 ; 0,06382]. S8 reprend 50 % de P20-A,
25 % de S5 historique et 25 % de S5 diversifié. Son score public est
3,04037, gain 0,01697 sur S7. L’effet isolé de chaque branche ne peut
pas être déduit de ce seul score public.

Ces branches et le correcteur sont intégrés via S8 dans S11. La
diversification du seul correcteur n’a pas amélioré P12. Les intervalles
conditionnent sur les prédictions et les plis ont servi à choisir les
variantes.

Sources [P12](../campagne_p12/BILAN.md),
[P20-B](../campagne_p20/BILAN_P20_B.md),
[P20-D](../campagne_p20/BILAN_P20_D.md),
[P21-A](../campagne_p21/BILAN_P21_A_PHASE1.md),
[S8](../submission8/kaggle_result.json).

### 3. Partage des régimes de négociation

P22 distingue les masses à 0 et 0,3 et la distribution des autres remises.
Il utilise la médiane de la distribution complète, avec partage entre
prix fermes et négociables. Sur 220319, le mélange 50/50 avec S8
atteint 3,10272 contre 3,12259 pour S8, sur 2/5 plis favorables,
IC corrigé incluant zéro. Le modèle seul atteint 3,18180.

La complémentarité a été utile dans la recette finale S9, qui vaut
effectivement **75 % S8 + 25 % P22 partagé**. La sélection P25-bis
sur le train complet a choisi alpha 1,5 et reproduit S8 à la précision
numérique. Le mélange annoncé initialement 50/25/25 s’est donc réduit
à 75/25. S9 obtient 3,09992 en local et 3,01505 sur Kaggle,
gain public 0,02532 sur S8. Le gain public concerne le mélange complet,
pas un effet isolé de la calibration des masses.

Les interactions avec vendeur, prix relatif et valorisation sont
plausibles. L’ancienne comparaison à `professional` était nulle puisque
les catégories sont `dealer` et `private` dans les données. Elle est
conservée dans S8 pour la parité historique et corrigée dans P22.

Sources [P22](../campagne_p22/BILAN.md),
[P26](../campagne_p26/BILAN.md), [S9](../submission9/manifest.json),
[audit P28](../campagne_p28/BILAN.md).

### 4. Information géographique locale

P43 montre une corrélation des résidus de S9 de 0,199 sous 0,01°,
contre −0,007 au-delà de 0,06°, sur des paires de vendeurs distincts.
Ces paires se recouvrent. La règle ajoute à S9 une différence entre
remise moyenne des voisins et moyenne de la ville, avec rétrécissement.
Elle peut capter une structure locale non représentée par les variables
globales. Elle ne démontre pas un effet causal du quartier. Les 39
permutations de coordonnées de P43 ont toutes perdu face à S9.

P44 à 0,02° obtient 3,00554 contre 3,09992 pour S9 sur 220319.
P44 est confirmé sur les découpages 8173 et 9029, avec gains de 0,09666
et 0,10289. P45 adapte le voisinage à au plus 20 annonces à moins de
0,04°, dans la même ville et chez d’autres vendeurs. La correction est
0,5 × n/(n+5) × (moyenne locale − moyenne ville). Pour les prix fermes
ou sans voisin, S9 est conservé. P45 atteint 2,99084 sur 220319,
gain 0,01470 sur P44, 5/5 plis, IC [0,00461 ; 0,02537].
P46 confirme des gains sur P44 de 0,01190 et 0,01056 sur deux
nouveaux découpages, chacun favorable sur 5/5 plis. S11 intègre
directement cette règle. Son score public est 2,90427, gain 0,11078
sur S9.

L’ajustement local complète les estimations économiques de S9. La
confirmation porte sur les mêmes annonces réparties autrement, et les
scores publics portent sur une partie du test. Aucun score privé n’est
disponible ici.

Sources [P43](../campagne_p43_geographie/BILAN.md),
[P44](../campagne_p44/BILAN.md), [P45](../campagne_p45/BILAN.md),
[P46](../campagne_p46/BILAN.md), [S11](../campagne_p46/submission11_result.json).

## Expériences incomplètes et pistes secondaires

| Campagne | Ce qui a été fait | Limite et décision |
|---|---|---|
| P15 | Politique de correction avec abstention sur les OOF P12, couverture nulle, gain 0. | Pas de reconstruction entièrement imbriquée. Confirmation estimée à 25–55 min à l’époque, faible priorité. |
| P25-bis | Sélection adaptative sur cinq plis externes, alpha 0,5/1,5/5/15 via HGB simplifié. 3,11304 contre 3,12259 pour S8, 2/5 plis favorables. | Alpha fixes évalués partiellement, sélection complète non testée. IC corrigé [−0,00870 ; 0,02780]. Le choix final 1,5 reproduit S8. |
| P28 | Calibration et décision probabiliste sur un pli corrigé, 3,27427 contre 3,28718. | Arrêt au budget, quatre plis absents. Résidus très corrélés, coût historique élevé. H1 non réfutée, priorité faible. |
| P48 | Zones radiales 2,98700 et densité 2,98733 contre 2,99084, gains de 0,00384 et 0,00352, 5/5 plis. | Petits gains exploratoires sur plis réutilisés, aucune confirmation distincte ni score public. |
| P55 | P54 restreint aux anciens négociables sans km atteint 2,98010 contre 2,99084. | Règle remarquée sur les mêmes plis. IC global corrigé [−0,00769 ; 0,02980]. Pas de confirmation indépendante. |
| P63-A / P64 / P69 / P70 | Pilotes réellement exécutés. FT-Transformer 4,08366, multi-graines moyen 3,21665, champ partagé 3,70370, copule corrigée 3,65320, contre S11 3,20976 sur le pli pilote. | Pas d’extension. Contrôle par permutation de P69 non réalisé. P63-B n’a pas été entraîné. Les résultats ne rejettent pas toute la famille. |

P52, P56 et P59 n’ont pas de bilan autonome identifié dans l’index
historique. Aucun résultat prédictif ne leur est attribué. P60 a été
préparée mais le snapping n’a pas été évalué faute de prédictions
internes compatibles. Les projets non évalués ne sont pas des échecs mesurés.

Sources [P40](../campagne_p40/BILAN.md), [P48](../campagne_p48/BILAN.md),
[P55](../campagne_p55/BILAN.md), [P60](../campagne_p60/CLOTURE.md),
[P63-A](../campagne_p63_a/BILAN.md), [P64](../campagne_p64/BILAN.md),
[P65](../campagne_p65/BILAN.md), [P69](../campagne_p69/CLOTURE.md),
[P70](../campagne_p70/BILAN.md).

## Autres résultats et propositions

- P4–P11 ont étudié les termes de version, le kilométrage latent,
  les modèles locaux et des architectures alternatives. P9 lambda 2
  perd 0,00296 sur cinq plis. P10 rang 2 et P11 ne justifient pas
  de remplacement. Les résultats de diagnostics P5 ne constituent
  pas des gains prédictifs.
- P13–P19 ont testé valeur conjointe, régimes, abstention, contexte
  spatial/économique, entretien, paires et absence de km. Les modèles
  testés ne dépassent pas robustement P12. P13-bis résout la
  convergence sur un pli, sans résoudre la perte prédictive.
- P20–P26 ont aussi examiné noyaux, hiérarchie, boosting lissé et
  régularisation. P25 capacité gagne 0,00632 en mélange, IC incluant
  zéro. P25-bis est adaptatif. P26 sans nouvel entraînement et S9
  final n’ont pas la même composition effective.
- P27 est un audit. P28 est suspendue. P29 masse séparée obtient
  3,09463 contre 3,09992 pour S9, gain 0,00529 exploratoire.
  La formulation censurée testée perd. P30 inverse perd, P31 mélange
  75 % S9 / 25 % P29 masse gagne 0,00844 avec IC incluant zéro.
  P32 CatBoost ne dépasse pas S9.
- P33 et P35 sont des audits. P34 extraction technique gagne environ
  0,00582 sur 3/5 plis, sans promotion. P36 courbes partagées perd,
  P37 prix relatif améliore les SVR directs, P38 montre un gain de
  prix relatif dans chaque famille testée, sans dépasser S9. P39
  examine la représentativité des plis. P40 et P41 ne sont pas des
  preuves de gain sur la référence.
- P42 partage les pentes des seuils avec gain 0,04028 sur son
  témoin direct, mais perd face à S9. La soumission S10 à 3,08722
  est défavorable. P47 et P49–P50 n’apportent pas de gain robuste.
  P51 est descriptif, P53 et P54 ne confirment pas de correction.
- P57 détecte un signal de signe, en partie lié aux masses.
  P58 ne valide pas de gain de MAE après correction des comparaisons.
  P61 ne confirme pas l’identité physique des annonces et P62
  échoue au filtre descriptif. P65–P67 sont des diagnostics ou des
  filtres, sans nouvelle amélioration. P68 propose des architectures,
  P69–P70 ne dépassent pas S11 sur leurs pilotes.

## Deux priorités au maximum

1. **P55, correction locale limitée au segment prédéfini**. Le gain
   exploratoire est plus grand que celui de P48, mais son intervalle
   couvre zéro et le choix a été guidé par ces mêmes données. Avant
   toute promotion, figer la règle et vérifier sa stabilité hors des
   plis utilisés pour la choisir. Aucun nouvel essai n’est lancé ici.
2. **P48, zones radiales par ville**. Le gain est très faible mais
   cohérent sur cinq plis. Une vérification séparée de la règle figée
   serait nécessaire. Tester d’abord son apport marginal face à S11,
   car S11 exploite déjà la géographie. Sa priorité est faible si
   l’objectif est un gain substantiel.

Ces pistes restent exploratoires. Aucun nouvel entraînement ni nouvelle
architecture n’est recommandé sur la seule base de ce bilan.

## Limites générales

Les validations utilisent des graines et parfois des références différentes.
Comparer uniquement les pertes appariées d’un même protocole. Les plis de
développement ont été réutilisés de nombreuses fois. Les bootstrap par
vendeur mesurent une incertitude conditionnelle aux prédictions, et ne
couvrent pas nécessairement la sélection adaptative de toutes les campagnes.
Les découpages répétés des mêmes annonces ne créent pas de nouvelles
observations. Le classement public et les scores Kaggle sont des résultats
rapportés dans les archives, pas une mesure des méthodes concurrentes.

S11, les anciennes soumissions et les partitions de confirmation restent
inchangés. P71 n’a effectué aucun entraînement, envoi Kaggle ou opération Git.
