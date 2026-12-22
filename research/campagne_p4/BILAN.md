# Campagne P4 · écran scientifique initial

**Date : 13 décembre 2026.** Référence figée : `decote_net`, MAE locale confirmée P3 de **3,20607** sur les partitions 731 et 1907. La cinquième soumission et son archive n’ont pas été modifiées. Aucune soumission Kaggle, aucun commit ni push.

## Résumé de décision

Deux idées ont été comparées au pipeline `decote_net` inchangé, sur les mêmes deux plis d’un nouveau KFold (graine 314159). Les MAE de référence y sont 3,16325 et 3,26117. Leur moyenne de 3,21221 diffère légèrement du résultat P3 parce que les découpages sont différents; il ne faut pas comparer ces nombres comme si les échantillons évalués étaient identiques.

| Expérience | Pli 1 : référence → candidat | Pli 2 : référence → candidat | MAE moyenne référence | MAE moyenne candidat | Gain moyen | Temps candidat |
|---|---:|---:|---:|---:|---:|---:|
| Kilométrage latent, trois quantiles | 3,16325 → 3,14491 | 3,26117 → 3,27619 | 3,21221 | 3,21055 | **+0,00166** | 100,8 s |
| Termes de version avec partage marque–terme | 3,16325 → 3,17635 | 3,26117 → 3,30766 | 3,21221 | 3,24200 | **−0,02979** | 113,7 s |

Le gain est « référence moins candidat »; positif signifie une baisse de MAE. Le petit gain kilométrique change de signe entre les plis et est bien inférieur au seuil pratique de 0,02. Le modèle de versions perd sur les deux plis. **Aucune piste ne franchit le filtre de présélection : aucune validation complète n’a été lancée.** Il serait injustifié d’annoncer un progrès robuste ou de modifier le candidat.

Le temps d’exécution cumulé des comparaisons, y compris les deux calculs de référence répétés pour garantir l’appariement, est d’environ **404 s (6 min 44 s)**. Le reste de la campagne (descriptifs, contrôles et import technique) est resté léger. Le budget de calcul d’environ 30 minutes n’a pas été dépassé.

## Protocole et prévention des fuites

- Les deux plis de développement sont les plis 1 et 2 du KFold à graine 314159. Ils ne recouvrent pas les protocoles réservés P3 731 et 1907. Les graines **8173 et 9029** sont consignées comme partitions de confirmation futures et n’ont pas été utilisées.
- La référence est appelée avec sa fonction P3 gelée. Pour chaque pli externe, `discount` et le vecteur cible des 1 000 observations évaluées sont masqués en mémoire avant le pipeline. La restauration est faite même en cas d’erreur.
- La cible auxiliaire du Ridge reste le logarithme du prix net, calculée uniquement sur les sous-ensembles d’apprentissage. Ses prédictions destinées aux lignes d’apprentissage sont hors pli. Les variables du pipeline et les vocabularies Ridge sont reconstruites dans leurs plis internes.
- L’expérience de kilométrage ajuste ses trois quantiles sur les seuls kilométrages observés dans le sous-pli d’apprentissage. Les prédicteurs retirent `id`, `discount`, `n_messages`, `km`, `price_mad` et `seller_id`. Les estimations Q20/Q50/Q80 sont transformées en bases moyennes (kilométrage, carré, logarithme) et en mesures de dispersion; elles ne sont pas traitées comme des valeurs observées.
- L’expérience de version extrait des termes de texte et des interactions marque–terme. Les fréquences/vocabularies et les coefficients sont déterminés seulement dans le sous-pli d’apprentissage. Le texte est celui du CSV officiel. `n_messages` et toute donnée externe sont exclus.
- Les partitions sont partagées entre référence et candidat. Les scores par pli sont fournis ci-dessus et dans les CSV de résultat. Avec seulement deux plis de tri, les écarts-types et intervalles seraient peu informatifs; aucun intervalle de confiance ni prétendu test de significativité n’est présenté.

## 1. Kilométrage latent

### Objectif et hypothèse

La Ridge de référence traite le kilométrage manquant par un indicateur et l’année, sans injecter d’estimation ponctuelle de km. L’hypothèse était que plusieurs kilométrages plausibles, et leur dispersion, amélioreraient l’estimation du prix net des voitures anciennes dont le kilométrage manque.

### Méthode

Un LightGBM quantile (Q20, Q50, Q80; 160 arbres, 12 feuilles, taux 0,04) est ajusté sur les lignes du sous-pli avec kilométrage connu. Des bases non linéaires sont moyennées sur ces trois scénarios. L’écart entre quantiles et l’écart-type du log-km forment des variables d’incertitude. Cette étape est répétée dans chacun des plis auxiliaires de la Ridge, y compris pendant la correction des résidus.

### Résultats et interprétation

La MAE passe de 3,21221 à 3,21055 en moyenne, soit **0,00166** point gagné. Le pli 1 gagne 0,01834; le pli 2 perd 0,01502. Les plis d’évaluation comportent respectivement 180 et 175 km manquants. La moyenne presque nulle et le changement de signe indiquent que la complexité ajoutée ne fournit pas, à ce stade, de signal de généralisation stable.

### Conclusion

Ne pas poursuivre cette variante à validation complète. Une étape ultérieure ne serait justifiée que par une hypothèse différente sur le caractère non aléatoire des km manquants ou par une mesure fiable de l’incertitude, et devra distinguer les km manquants anciens des récents sans sélectionner sur les plis réservés.

## 2. Régimes de négociation et masses à 0 % / 0,3 %

### Constats observés

Sur les 3 794 annonces négociables, la médiane vaut 0,3 % chez les professionnels et 6,1 % chez les particuliers. La remise vaut exactement zéro pour 42,0 % des professionnels contre 7,2 % des particuliers; elle est au plus 0,3 % pour 54,4 % contre 22,2 %. Les prix fermes forment un régime distinct : 95,2 % des annonces professionnelles et 72,9 % des annonces de particuliers ont une remise nulle.

### Vérification des travaux antérieurs et décision

La campagne antérieure a déjà testé les variables de professionnalisme, des modèles spécialisés par vendeur et des distributions globales avec masses à zéro et 0,3 %. Ces expériences n’ont pas amélioré la référence retenue (la variante professionnelle perdait environ 0,03 point sur les protocoles antérieurs; le hurdle conditionnel médian perdait environ 0,11–0,13). Une moyenne par vendeur/peer avait aussi été évaluée sans gain utile. Elles ne sont donc pas répétées ici.

Le contraste entre vendeurs est descriptivement très fort, mais n’établit pas à lui seul qu’une nouvelle correction soit généralisable. La prochaine hypothèse vraiment distincte devrait exploiter uniquement les professionnels récurrents autorisés, avec rétrécissement fort et validation groupée, et démontrer un gain au-delà des informations vendeur déjà utilisées par le modèle. Cette piste n’a pas été entraînée dans P4.

## 3. Décote hiérarchique et texte des versions

### Objectif et hypothèse

La Ridge de référence partage des effets par marque et modèle, mais n’exploite pas les libellés de version. Comme les libellés sont souvent uniques, des termes récurrents de finition ou de transmission pourraient partager de l’information entre modèles et marques.

### Résultats

Un vocabulaire ajusté dans chaque sous-pli retient les termes vus au moins 12 fois et les interactions marque–terme vues au moins 10 fois, avec coefficients réduits pour partager l’effet. Les indicateurs de longueur, d’absence et de puissance extraite de « bhp/ps/hp » complètent le modèle. La MAE moyenne monte de 3,21221 à **3,24200**, et le candidat perd 0,01310 puis 0,04649 point sur les deux plis.

Dans le train, 1 668 versions sur 5 000 sont manquantes; parmi les 3 332 présentes, 2 971 chaînes sont distinctes. Le vocabulaire contient 399 termes observés au moins dix fois (avant filtrage). Cette forte cardinalité explique pourquoi une représentation brute est peu soutenue par les répétitions. Le résultat négatif suggère que les termes partagés testés ici ajoutent du bruit, ou recouvrent déjà l’information captée par la marque, le modèle, le moteur et les variables d’annonce.

### Conclusion

Abandonner cette représentation telle quelle. Une extraction future de puissance/transmission ne devrait être envisagée que comme ablation ciblée, avec contrôle d’extraction et comparaison isolée; ne pas relancer un modèle texte générique.

## 4. Structure statistique et distribution de la cible

### Faits observés dans `train.csv`

- 5 000 lignes, 308 valeurs distinctes de `discount`; toutes les remises sont enregistrées avec un chiffre après la virgule. La remise va de 0 à 39,4 %, avec médiane 1,5 %, troisième quartile 8,9 % et 90e percentile 15,3 %.
- 1 787 remises (35,74 %) sont exactement nulles; 542 (10,84 %) valent 0,3 %. Au total, 64,46 % des observations sont sur une grille de multiples de 0,3. Il s’agit d’un empilement empirique, pas d’une loi garantie pour toutes les annonces.
- Chez les négociables anciens (immatriculation ≤ 2011), 34,1 % des km manquent, contre 6,0 % pour les années plus récentes. La médiane de remise passe simultanément de 2,85 % (récents) à 8,10 % (anciens). Ces groupes diffèrent aussi par composition; on ne peut pas attribuer l’écart au seul kilométrage manquant.
- Les libellés de version sont à forte cardinalité (détails ci-dessus). Le mois 9 ne compte que quatre lignes, donc les écarts mensuels visibles ne justifient pas une saisonnalité nouvelle.

### Interprétation et recommandations

La cible a un mélange de masse ponctuelle à zéro et de valeurs décimales, ainsi qu’une longue queue à droite. Cette structure justifie une métrique MAE et des analyses par régime, mais les modèles de seuils déjà testés ont montré qu’une bonne calibration marginale ne suffit pas à réduire l’erreur. Les remises à 0,3 % ne constituent pas une règle universelle : leur fréquence et le taux de zéros changent avec le vendeur et `price_firm`.

## Données, reproductibilité et intégrité des références

Seuls les CSV officiels et les résultats historiques locaux du projet ont été consultés; aucun apport externe, préentraîné ou réseau n’a été utilisé. Les seules observations évaluées sont les plis train masqués. Aucun test Kaggle n’a été prédit.

Environnement d’exécution : Python 3.12.13, scikit-learn 1.9.1, LightGBM 4.7.0, pandas 3.1.1, NumPy 2.5.4. Les commandes reproductibles, depuis la racine, sont :

```powershell
.venv-windows\Scripts\python.exe -B -m research.campagne_p4.km_scenarios
.venv-windows\Scripts\python.exe -B -m research.campagne_p4.version_ridge
```

Résultats enregistrés : [écran kilométrage](screen_km_scenarios.csv), [écran versions](screen_version_hierarchy.csv). Les scripts P4 sont autonomes et les sources P0–P3 restent intactes. Empreinte SHA-256 de `data/train.csv` : `a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0`.

Les artefacts de la cinquième soumission n’ont pas été ouverts en écriture ni remplacés. Empreintes observées après la campagne : modèle `models/decote_net_submission5_20261213.joblib`, `17f382e3e94cf3e7ccdb833074d71cea2077a5392b2da8821b951e827444a4b8`; fichier `submissions/submission5_decote_net_20261213.csv`, `eb1240c1773aa6be554380bf872b6bad19db96cfab9d8fba3d8577303c2bbd92`; archive de confirmation `research/confirmation_p3/decote_net_P3.zip`, `a589de357923b947290291bc08db0f3e2d6c3699b1526b2146bf31118247806b`.

## Suite proposée

La campagne P4 n’a pas déplacé la référence. Le modèle à conserver reste `decote_net` (3,20607 sur la confirmation P3). La prochaine campagne devrait prioriser une hypothèse réellement nouvelle sur la disponibilité non aléatoire du km ancien, plutôt qu’une imputation ponctuelle, ainsi qu’un diagnostic du gap de généralisation professionnel/particulier sans re-tester les encodages ou hurdle déjà écartés. Tout candidat devra d’abord gagner au moins 0,02 point sur deux plis de tri appariés, puis être confirmé sur les graines réservées 8173 et 9029 sans les utiliser pour régler ses paramètres.
