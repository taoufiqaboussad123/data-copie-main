# P37 · Revue des variables du challenge

Cette revue s'appuie sur les fichiers locaux [train](../../data/train.csv) et [test](../../data/test.csv) et sur [l'énoncé du kit](../../README.md). Il s'agit d'un dictionnaire de travail déduit des noms et des valeurs. Le kit renvoie à Kaggle pour le règlement et les définitions complètes. Ces documents ne figurent pas dans les fichiers locaux consultés. Aucun accès Internet. La colonne de messages est exclue dès la lecture et aucun indicateur n'en est tiré.

Les effectifs de valeurs manquantes sont indiqués dans l'ordre train / test. Les médianes de remise et les corrélations de rang ρ concernent les **3 794 annonces négociables**, sauf précision contraire. Les corrélations utilisent les valeurs observées deux à deux, après correction des unités. Les différences entre groupes peuvent résulter du type de vendeur, de l'année ou d'autres variables. Une colonne écartée de ce premier test peut rester informative.

## Structure et cible

| Champ | Observation | Décision |
|---|---|---|
| `id` | 5 000 et 3 000 identifiants uniques, sans intersection. Le fichier exemple suit le test. | Alignement et contrôles uniquement. |
| `discount` | 308 valeurs sur 5 000 lignes, de 0 à 39,4 %, toutes au dixième. 1 787 zéros, 542 valeurs à 0,3 %, 2 671 au-dessus. Médiane 1,5 %, moyenne 5,234 %. | Prédire en points de remise. Aucun passage au prix net. |
| `price_firm` | 1 206 fermes sur 5 000, 736 sur 3 000. Parmi les fermes, 95,2 % de zéros chez les professionnels et 72,9 % chez les particuliers. | Règle zéro sur les fermes. Garder ces lignes pour les statistiques de prix et le calcul de MAE. |
| `price_mad` | Train sans valeur entre 739,5 et 6 500, test entre 823 et 6 000. Après multiplication des petits prix par 1 000, les 8 000 sont multiples de 500. | Corriger 63 / 34 valeurs sous 1 000. Conserver log du prix corrigé. Tester une mesure de prix relatif. |

Aucun doublon exact sur l'ensemble des colonnes communes hors identifiant et messages, dans chaque fichier ou entre les deux. Deux annonces d'un même véhicule peuvent malgré tout être différentes. La normalisation des unités est une hypothèse confortée par les ruptures de support. Aucun prix extrême n'est retiré. Sur les 56 négociables au prix initial inférieur à 1 000, la médiane est de 6,9 contre 4,2 pour les autres. C'est un petit groupe, à surveiller séparément.

## Véhicule et état

| Champ | Observation | Décision initiale |
|---|---|---|
| `make` | 54 marques. Une annonce test porte une marque inconnue du train. | Sert à définir le groupe de prix avec le modèle. |
| `model` | 488 noms. « Roadster » apparaît chez deux marques. 80 lignes test ont un nom inconnu. | Utiliser le couple marque-modèle dans la comparaison de prix. Pas de code entier arbitraire. |
| `version` | 1 668 / 1 048 absences. 2 971 libellés pour 3 332 valeurs train présentes. Dans le test, 1 531 des 1 952 valeurs renseignées sont inédites. | Écarter le texte intégral et les extractions au premier essai. |
| `reg_year` | 20 années, de 1995 à 2018. ρ = −0,269. Trois lignes en 1995. | Conserver l'année telle quelle. Ne pas supposer que la vente a eu lieu en 2026. |
| `km` | 816 / 462 absences, 184 / 103 zéros. Médianes de remise 9,25 si absent, 1,50 si nul et 3,80 si positif. | Conserver le zéro. Imputer seulement les absences et conserver un indicateur. |
| `engine_l` | Train de 0,6 à 6,8 puis de 900 à 6 000. Test de 0,9 à 6 puis de 1 000 à 6 300. | Diviser les valeurs > 10 par 1 000, soit 229 / 118 cas. Conserver une mesure de la motorisation. |
| `fiscal_power` | De 5 à 26 dans le train. ρ = 0,928 avec la cylindrée normalisée. | Écarter ce deuxième indicateur. Ne pas l'assimiler à une puissance mécanique. |
| `gearbox` | 0 / 2 absences. Sur les négociables, médianes 4,8 manuelle et 3,4 automatique. Seulement trois semi-automatiques. | Écarter au premier passage. Différence brute possiblement liée au parc. |
| `fuel` | 8 / 6 absences. Diesel 4,2 et essence 4,3. Les autres libellés sont rares, avec des doubles espaces. | Uniformiser les espaces dans le diagnostic. Écarter du modèle compact. |
| `body_type` | 505 / 304 absences. 14 catégories, dont plusieurs avec moins de 10 négociables. | Écarter, composition partiellement captée par le modèle du véhicule. |
| `color` | 1 047 / 704 absences. 18 teintes, médianes de 2,8 pour rouge et 5,75 pour argent. | Écarter. L'association brute ne sépare pas la couleur de la gamme et de l'année. |
| `seats` | 588 / 375 absences, ρ = +0,009. Deux cas à trois places dans le test, aucun dans le train. | Écarter. Aucune correction arbitraire de ces deux cas. |
| `doors` | 591 / 341 absences, ρ = −0,021. Deux négociables à six portes. | Écarter. Ne pas forcer une concordance avec la version. |
| `origin` | Trois modalités, médianes de 4,2 à 4,7. | Écarter au premier passage. |
| `first_owner` | Binaire complet. Médianes 4,3 et 4,1. | Écarter au premier passage. |
| `service_history` | 1 718 / 1 066 absences. Médianes 2,8 pour oui, 6,1 pour non, 5,4 si inconnu. | Conserver trois modalités. L'absence ne signifie pas « non ». |

Pour les véhicules de 2011 ou avant, les médianes de remise sont de 10,25 sans km et 7,15 avec km. Pour les véhicules plus récents, elles sont de 5,65 et 2,75. La disponibilité du kilométrage reste informative après cette séparation grossière. Année et km sont fortement liés (ρ = −0,842). On évite le ratio km par année d'usage, car la date exacte de vente est inconnue.

## Lieu, calendrier, vendeur et annonce

| Champ | Observation | Décision initiale |
|---|---|---|
| `city` | Dix villes sans absence. Médianes de 1,6 à Casablanca à 7,35 à Tétouan. Chez les particuliers seuls, 3,5 et 8,2. | Conserver la ville comme catégorie. |
| `lat` | 1 083 valeurs, ρ = −0,004. | Écarter. Le rang géographique n'est pas une mesure de marché. |
| `lon` | 1 344 valeurs, ρ = +0,011. | Écarter. Une structure spatiale locale reste possible. |
| `post_month` | Mois 1 à 9, seulement quatre annonces train au mois 9. ρ = −0,016. | Écarter. Aucun découpage chronologique fiable ne découle du mois seul. |
| `ad_weekday` | 1 à 7, médianes de 4,0 à 4,85. | Écarter. Ne pas déduire le jour correspondant à chaque code. |
| `ad_hour` | 0 à 23. ρ = −0,002. Des variations horaires existent, peu d'exemples à certaines heures. | Écarter. Le rang ne permet pas d'exclure un cycle. |
| `seller_type` | Médiane 0,3 chez les 1 435 professionnels négociables, 6,1 chez les 2 359 particuliers. | Conserver explicitement. |
| `seller_id` | 129 professionnels et 2 957 particuliers distincts dans le train. Aucun particulier test ne revient, 1 175 sur 1 176 lignes professionnelles test ont un vendeur connu. | Unité de regroupement pour l'incertitude. Écarter de la prédiction. |
| `seller_n_ads` | Dans le train, 1 à 4 pour les particuliers et 13 à 2 280 pour les professionnels. Dans le test, 1 à 5 et 3 à 2 278. | Conserver le type explicite. Un seuil de volume parfait sur le train se tromperait dans le test. |
| `seller_since_months` | ρ = −0,071 globalement, +0,008 et −0,002 par type. | Écarter. |
| `phone_verified` | Binaire, médianes 4,3 et 4,2. | Écarter. |
| `n_photos` | De 0 à 10. La relation décroissante subsiste par type de vendeur. | Conserver le compte brut. |
| `title_length` | 8 à 69 dans le train, jusqu'à 72 dans le test. ρ = −0,001. | Écarter sans plafonner les valeurs. |
| `desc_length` | ρ = −0,206 globalement, −0,011 et −0,019 par type. | Écarter. Le changement de population explique une partie importante de l'association. |

## Les 16 options

Chaque option est binaire et complète dans les deux CSV. Le tableau donne le nombre de présences sur 5 000 et la corrélation de rang avec la remise sur les négociables. Chacune a été examinée séparément.

| Option | Présences | ρ |
|---|---:|---:|
| opt_vitres_electriques | 3 050 | +0,003 |
| opt_bluetooth | 2 901 | −0,006 |
| opt_jantes_alu | 2 733 | −0,014 |
| opt_climatisation | 2 323 | +0,012 |
| opt_airbags | 2 161 | −0,010 |
| opt_verrouillage_central | 2 200 | +0,008 |
| opt_camera_recul | 2 073 | −0,003 |
| opt_abs | 2 003 | +0,001 |
| opt_sieges_cuir | 1 799 | −0,019 |
| opt_limiteur_vitesse | 1 764 | −0,001 |
| opt_regulateur_vitesse | 1 785 | −0,010 |
| opt_radar_recul | 1 699 | +0,010 |
| opt_ordinateur_bord | 1 614 | −0,008 |
| opt_esp | 1 568 | +0,008 |
| opt_gps | 1 444 | +0,017 |
| opt_toit_ouvrant | 727 | +0,005 |

La somme des options a une corrélation de −0,007. Aucune option n'est retenue au premier passage. Une option peut modifier le prix de référence ou avoir un effet en interaction malgré une association marginale faible. Ces résultats ne justifient pas de l'exclure définitivement.

[Plan des essais](PLAN.md) · [Profil chiffré, effectifs et quartiles](diagnostic.json) · [Calculs](diagnostic.py)
