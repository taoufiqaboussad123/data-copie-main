# P43 · Les annonces proches ont-elles les mêmes erreurs ?

**Oui, sur les archives locales.** Une comparaison de quartier à l'intérieur de chaque ville améliore S9 de 0,09438 point sur les cinq plis de développement. La MAE passe de 3,09992 à **3,00554**. Aucun score Kaggle n'est disponible pour cette règle. Il s'agit d'une découverte exploratoire sur des plis déjà largement utilisés.

## Pourquoi revenir à la géographie ?

La [dixième soumission](../campagne_p42/submission10_result.json) a obtenu 3,08722 contre 3,01505 pour S9. La perte publique de 0,07217 est proche de la perte locale de 0,06737. La capture du classement ne permet pas d'identifier les méthodes concurrentes. P42 était déjà terminée. Aucune raison de la relancer.

[P7](../campagne_p7/BILAN.md) avait mesuré des associations faibles de latitude et longitude avec l'erreur absolue. [P37](../campagne_p37_simplicite/VARIABLES.md) montrait aussi peu de relation nationale avec la remise. Notre mesure porte sur le **sens de l'erreur dans un voisinage de la même ville**.

Premier indice, la corrélation du rang de distance au centre des annonces avec le signe de Y − S9 vaut −0,007 au niveau national. Dans Fès elle atteint −0,281, dans Rabat −0,181 et dans Tanger +0,223. La position centrale est la médiane des coordonnées de la ville dans les autres plis. Ce n'est pas une localisation administrative. Les relations opposées se compensent. Une translation constante idéale par ville ne gagnerait que 0,00088 sur les négociables ramenée au total, contre 0,05313 avec quatre zones radiales par ville. Ces deux bornes utilisent les réponses et concernent des groupes fixes sans écrêtage. Un voisinage mobile est une autre famille.

## Vérification sans réutiliser les réponses de validation

On compare des annonces négociables de vendeurs différents, dans la même ville et le même pli externe. Ainsi la prédiction S9 d'une annonce n'a vu la réponse d'aucune des deux. Distance euclidienne sur les coordonnées brutes en degrés, sans source externe. Corrélation symétrisée, une paire et son orientation inverse ayant le même poids.

| Distance | Paires | Corrélation des résidus | Corrélation des signes |
|---|---:|---:|---:|
| Moins de 0,01° | 3 667 | 0,199 | 0,104 |
| 0,01 à moins de 0,03° | 27 248 | 0,066 | 0,041 |
| 0,03 à moins de 0,06° | 65 395 | −0,004 | −0,002 |
| Au moins 0,06° | 118 573 | −0,007 | −0,007 |

Les 3 667 premières paires couvrent 2 799 annonces. À type de vendeur, cohorte, disponibilité du kilométrage et tranche de prix communs, les 384 paires proches donnent 0,271 sur les résidus. En retirant chaque ville à tour de rôle, la corrélation des résidus sur toutes les paires proches reste entre 0,182 et 0,216. Les paires se recouvrent. Elles ne forment pas des réplications indépendantes.

Ensuite, chaque annonce est comparée aux remises observées **uniquement dans les quatre autres plis**. Pour 2 522 négociables ayant au moins cinq voisins à moins de 0,01°, l'écart entre remise moyenne des voisins et moyenne de la ville est corrélé à 0,331 au résidu et à 0,259 à son signe. La seconde corrélation est positive dans les dix villes. Elle reste à 0,243 après centrage dans les cellules pli × ville × type vendeur × année ≤ 2011 × km absent × prix corrigé (seuils 50 000 et 150 000 MAD). Ce centrage sert exclusivement au diagnostic.

## Une règle fixe, sans nouveau modèle

Pour une annonce négociable, utiliser les négociables du train du pli dans sa ville. Soit M leur remise moyenne. Parmi elles, retenir les annonces à distance strictement inférieure au rayon choisi et d'un vendeur différent. Soient n leur nombre et m leur moyenne.

    remise corrigée = borner entre 0 et 100 [S9 + 0,5 × n/(n+5) × (m − M)]

Si aucun voisin n'est disponible ou si le prix est ferme, garder S9. Tous les effectifs participent à cette règle. Le minimum de cinq voisins concernait seulement la corrélation descriptive. M utilise toute la ville du train du pli, m exclut le vendeur concerné. Aucun résidu provenant d'un autre pli n'est utilisé comme variable. La remise moyenne locale mesure une association, sans interprétation causale.

| Archive et rayon | MAE initiale | MAE après règle | Gain | Plis gagnés |
|---|---:|---:|---:|---:|
| S9, 220319, 0,01° | 3,09992 | 3,01240 | 0,08752 | 5/5 |
| S9, 220319, 0,02° | 3,09992 | 3,00554 | 0,09438 | 5/5 |
| S8, 170319, 0,02° | 3,15345 | 3,05822 | 0,09523 | 5/5 |

Les gains S9 à 0,02° sont 0,07712, 0,11146, 0,07353, 0,10588 et 0,10389. Chez les particuliers le gain est de 0,14372 contre 0,02296 chez les professionnels, fermes incluses. Huit villes progressent. Meknès perd 0,00199 et Oujda 0,00598. Le gain hors d'une ville à tour de rôle reste entre 0,08517 et 0,10283.

**Contrôle négatif.** En mélangeant les couples de coordonnées dans chaque ville, pli et type de vendeur parmi les négociables, les 39 répétitions perdent toutes face à S9. Gain médian −0,02848, extrêmes −0,04733 et −0,01438. Les deux implémentations de la règle, distances exhaustives et arbre de recherche spatiale, concordent à 10⁻¹⁰ près sur le gain. Ce contrôle ne constitue pas une preuve de généralisation.

## Décision

Geler la règle 0,02° avant toute nouvelle comparaison. Deux rayons ont été observés après exploration des erreurs. Le second découpage utilise les mêmes 5 000 annonces et un autre modèle. Il apporte un contrôle de robustesse, sans constituer un échantillon indépendant. Aucun ajustement spécifique par ville ou vendeur n'est justifié à ce stade. La prochaine comparaison utile serait S9 contre S9 avec cette seule règle sur des plis non consultés, après autorisation. Aucun passage automatique à une soumission. L'objectif 2,50 reste éloigné.

[Script](audit.py) · [Chiffres](diagnostic.json). Depuis la racine, exécuter `.venv-windows/Scripts/python.exe -B research/campagne_p43_geographie/audit.py`. Les seules entrées sont les CSV officiels sans la colonne de messages et les sorties OOF P21, P31 et P42. La lecture du test est limitée à la couverture géographique. Aucun entraînement, modèle préentraîné externe, calcul de remise test, utilisation des réserves, envoi ou opération Git.
