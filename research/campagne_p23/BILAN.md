# P23 · bilan scientifique de la valorisation hiérarchique

## Décision

Conserver S8. Aucune variante ne franchit les trois critères préenregistrés. Le mélange prioritaire est presque neutre, avec une MAE de 3,12746 contre 3,12259 pour S8. La meilleure variante hiérarchique seule perd 0,01382 point. Aucun résultat ne justifie une nouvelle soumission.

## Méthode

Les cinq plis externes sont exactement ceux de P22, graine 220319. Les prédictions S8 archivées dans P22 servent de témoin. Seule la branche A/B, de poids 50 %, est remplacée. Les branches S5 historique et diversifiée gardent chacune 25 %. La prédiction candidate vaut `S8 + 0,5 × (branche nouvelle − branche A/B historique)`. La parité de la branche historique avec le finaliseur canonique a été vérifiée sur le premier pli, écart maximal nul.

La valorisation apprend `log(P)` et `−log(1−Y/100)` avec Ridge. Les coefficients globaux sont partagés, avec des écarts régularisés par marque, modèle, année, motorisation, carburant et kilométrage relatif à l’année. Les fonctions de l’année incluent des ruptures fixes. Les estimations des lignes d’apprentissage sont hors pli. Tout est reconstruit dans les sous-apprentissages du correcteur.

Pour chaque sous-apprentissage, trois répétitions de trois plis donnent des résidus hors pli du log-prix net. La variance résiduelle est plafonnée au 95e percentile, corrigée par une approximation de la variance de la moyenne des trois prédictions, puis régularisée par marque, modèle et groupe modèle–année–carburant. L’écart-type des neuf ajustements mesure séparément la sensibilité au découpage. Les comparables stricts partagent marque, modèle et carburant, avec au plus deux ans d’écart et 25 % de différence de cylindrée. Le kilométrage est contrôlé à un facteur deux quand il est connu des deux côtés.

Ces quantités sont des indicateurs. Les ajustements se recoupent, et le résidu inclut aussi les erreurs de spécification. La variance naturelle et l’incertitude du modèle ne sont pas identifiables exactement à partir de ces données. Le rétrécissement de la marge utilise la fiabilité fixée dans le protocole, sans réglage sur les plis externes.

## Résultats appariés

| Configuration | MAE OOF | Gain vs S8 | IC simultané 95 % | Plis favorables |
|---|---:|---:|---|---:|
| S8 | 3,12259 | — | — | — |
| Hiérarchique seule | 3,13641 | −0,01382 | [−0,03817 ; +0,01053] | 1/5 |
| Avec indicateurs | 3,14861 | −0,02601 | [−0,05103 ; −0,00099] | 1/5 |
| Marge ajustée | 3,15549 | −0,03290 | [−0,06065 ; −0,00514] | 1/5 |
| Mélange 50/50 | 3,12746 | −0,00487 | [−0,01757 ; +0,00783] | 2/5 |

| Pli | S8 | Hiérarchique | Indicateurs | Ajustée | Mélange |
|---|---:|---:|---:|---:|---:|
| 1 | 3,34052 | 3,28783 | 3,28301 | 3,29359 | 3,30342 |
| 2 | 3,09946 | 3,10859 | 3,11134 | 3,15028 | 3,09832 |
| 3 | 3,04517 | 3,12042 | 3,14501 | 3,11114 | 3,08431 |
| 4 | 2,94798 | 2,96582 | 2,97852 | 2,99695 | 2,95434 |
| 5 | 3,17984 | 3,19938 | 3,22514 | 3,22550 | 3,19693 |

Les IC utilisent 5 000 rééchantillonnages par vendeur et une correction simultanée max-|t| sur quatre contrastes. Ils sont conditionnels aux prédictions archivées. La répétition des mêmes données de développement limite leur portée.

## Segments

| Segment | n | S8 | Hiérarchique | Indicateurs | Ajustée | Mélange |
|---|---:|---:|---:|---:|---:|---:|
| Modèle rare | 917 | 3,3846 | 3,3932 | 3,4049 | 3,4187 | 3,3840 |
| Anciens ≤2011 | 1 906 | 4,4595 | 4,4931 | 4,5101 | 4,5084 | 4,4747 |
| Km absent | 816 | 5,7151 | 5,7229 | 5,7263 | 5,7200 | 5,7162 |
| Sans comparable | 919 | 3,4409 | 3,4454 | 3,4703 | 3,4668 | 3,4460 |
| Négociables anciens sans km | 492 | 6,5967 | 6,6131 | 6,6164 | 6,5810 | 6,6007 |

Un modèle est rare si son couple marque–modèle apparaît au plus cinq fois dans l’apprentissage externe. Sans comparable signifie aucun comparable strict dans les sous-ajustements de valorisation. Les groupes se recoupent et restent descriptifs.

## Incertitude et complémentarité

L’erreur du log-prix net reconstruit a une RMSE de 0,2328 et une MAE de 0,1607. La dispersion résiduelle moyenne estimée vaut 0,1968 et l’écart-type moyen entre partitions 0,0500. Le rang de l’incertitude totale est corrélé à l’erreur absolue à 0,2545. L’intervalle normal approximatif à 90 % couvre 90,16 % des observations, de 93,4 % dans le quintile le moins incertain à 86,8 % dans le plus incertain. Cette approximation sous-couvre les cas les plus difficiles.

| Quintile de dispersion | Écart-type prévu | RMSE observée | Couverture 90 % |
|---|---:|---:|---:|
| 1 | 0,1652 | 0,1539 | 93,4 % |
| 2 | 0,1842 | 0,1726 | 92,7 % |
| 3 | 0,1992 | 0,2185 | 89,1 % |
| 4 | 0,2169 | 0,2702 | 88,8 % |
| 5 | 0,2560 | 0,3112 | 86,8 % |

Les résidus signés de S8 et de la variante avec indicateurs ont une corrélation de 0,9908. Le mélange avec S8 atteint 0,9977. La complémentarité est faible et aucun gain global robuste n’est établi. La qualité d’un intervalle de valorisation ne garantit pas une meilleure MAE de remise.

## Coût et reproduction

Calcul terminé en environ 16 min 24 s, sous le budget de 50 minutes. [Protocole](PROTOCOLE.md) · [Valorisation](hierarchy.py) · [Entraînement](run.py) · [Analyse](analyze.py) · [Résultats](results.json) · [Segments](segments.csv) · [Empreintes et durées](run_info.json). Les cinq `fold_*.npz` conservent les prédictions et diagnostics hors pli. Reproduction depuis la racine avec le Python du projet, dans une copie sans sorties P23 existantes.

Seules les données officielles et les OOF S8 de P22 ont été utilisées. Aucun envoi Kaggle, aucun git add, commit ou push. Les partitions 8173/9029 restent réservées.
