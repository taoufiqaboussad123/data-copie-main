# P13-bis — diagnostic de convergence, pli 1 uniquement

## Décision et périmètre

Le diagnostic demandé a été exécuté sur le premier pli de développement seulement. Le modèle A a été réajusté selon la configuration P13; B a été initialisé à partir de la solution convergée de A, avec `delta = 0`. L'unique changement de configuration a été le plafond d'itérations de B, augmenté de 150 à 600. La fonction objectif, les variables, les pénalités, les bornes, les tolérances et les partitions sont restées identiques.

Aucune partition 8173 ou 9029 n'a été utilisée. Les données officielles du challenge sont les seules utilisées. Le statut confirme que S7 conserve son empreinte SHA-256 (`0573ecdc723b90fa8bb49b563c176bbe9eaefac81a1d5338e562adbc36590cc4`). Aucun entraînement sur les plis restants, aucune soumission et aucun accès Kaggle n'ont été effectués.

## Diagnostic de l'optimiseur

| Mesure | A | B |
|---|---:|---:|
| Itérations | 29 | 438 / 600 |
| Objectif initial | 4,378907 | 4,208352 |
| Objectif final | 4,208352 | 4,027356 |
| Norme infinie du gradient final | 4,58e-6 | 6,40e-5 |
| Norme du gradient par bloc (final) | b: 3,35e-6; k: 1,92e-7; gamma: 5,47e-6 | delta: 1,03e-4; b: 7,36e-5; k: 4,09e-5; gamma: 4,73e-5 |
| Message | Convergence par réduction relative de F | Convergence par réduction relative de F |

À l'itération 150, B avait un objectif de 4,035698 et une norme infinie du gradient de 2,38e-2. Entre les itérations 150 et 438, l'objectif a encore baissé de 0,00834 et le gradient a fortement diminué. À l'itération 438, L-BFGS-B s'est arrêté avec son critère de réduction relative de la fonction, avant d'atteindre le seuil de gradient `gtol=1e-6`; la norme finale est néanmoins faible et la vérification indépendante du gradient est excellente. Le problème P13 initial était donc principalement le plafond de 150 itérations, pas une divergence numérique.

La vérification par différences finies sur les 18 paramètres donne une erreur absolue mise à l'échelle maximale de 7,80e-10 au départ de B et 3,18e-9 à la solution finale. Cela confirme que le gradient codé correspond à l'objectif, aux points contrôlés.

### Conditionnement et échelles

Les variables continues X et Z sont centrées et mises à l'échelle à partir des seules observations d'apprentissage du pli. Les conditionnements des matrices de conception sont modérés : 6,13 pour X, 2,98 pour Z, 6,14 pour leur concaténation et 10,87 pour le prédicteur linéaire complet. Aucun rang déficient n'a été détecté.

La Hessienne locale de B est plus difficile : son conditionnement spectral estimé vaut environ 3,42e5 à l'initialisation et 2,15e5 à la solution. Elle reste positive dans cette approximation et aucune valeur propre n'est proche de zéro selon le seuil du diagnostic, mais les courbures diffèrent beaucoup. C'est cohérent avec une progression lente de L-BFGS-B et avec la sensibilité des paramètres, même si le problème n'est pas singulier.

À l'initialisation, `delta=0`; ses valeurs finales restent relativement modestes (norme 0,0997; maximum absolu 0,0816). Les termes `b`, `k` et `gamma` sont d'échelles différentes, et les composantes latentes Ridge ont une distribution large (écart OOF de prix estimé, quantiles 5–95 % : −0,303 à 0,419 en log). Les mises à l'échelle des prédicteurs et la régularisation réduisent les problèmes numériques; elles ne garantissent cependant pas une interprétation économique unique des composantes.

### Initialisation, identifiabilité et compatibilité

L'initialisation de B est exactement la solution convergée de A avec `delta=0` : l'objectif vaut 4,208351992 dans les deux cas et les prédictions sont identiques à la précision machine. Le gradient du bloc `delta` vaut toutefois 4,709 en norme au point de départ : l'objectif a une forte incitation à déplacer la valeur latente. B abaisse ensuite son objectif de 0,1810.

Cette architecture ne sépare pas parfaitement la « valeur intrinsèque » et le mécanisme de négociation : une variation de valeur latente peut être partiellement compensée par les paramètres vendeurs et la fonction de négociation. Le centrage, les pénalités et les bornes de `k` limitent cette liberté, mais ne rendent pas cette décomposition causale identifiable. Le résultat doit donc être interprété comme un modèle prédictif régularisé.

L-BFGS-B est compatible avec les bornes explicites sur `k` et avec l'objectif différentiable utilisé. Le lissage de la perte absolue évite le point anguleux de MAE; le comptage de saturation de la transformation softplus est nul au départ et à la solution. Aucun changement de fonction objectif n'est justifié par ce diagnostic. Une optimisation alternée n'est pas nécessaire pour obtenir la convergence du pli testé.

## Comparaison prédictive sur le pli 1

Les trois méthodes sont évaluées sur les mêmes 1 000 lignes de validation. La référence P12 est la référence locale archivée utilisée dans le protocole.

| Modèle | MAE | Écart à P12 (positif = moins bon) |
|---|---:|---:|
| P12, référence | 3,24467 | — |
| P13 A, valeur Ridge figée | 3,93330 | +0,68863 |
| P13 B, valeur latente conjointe | 3,71889 | +0,47422 |

B améliore A de 0,21441 point sur ce pli, mais reste 0,47422 point derrière P12. C'est un résultat strictement exploratoire sur un pli; il ne démontre ni robustesse inter-plis ni gain général.

| Segment | n | P12 | A | B |
|---|---:|---:|---:|---:|
| Professionnels fixes | 233 | 2,064 | 2,064 | 2,064 |
| Annonces négociables | 767 | 3,603 | 4,501 | 4,222 |
| Négociables, vendeurs pros | 300 | 3,337 | 3,855 | 3,726 |
| Négociables, particuliers | 467 | 3,775 | 4,916 | 4,540 |
| Négociables, kilométrage manquant | 126 | 6,644 | 7,785 | 7,438 |
| Négociables, kilométrage observé | 641 | 3,006 | 3,856 | 3,590 |
| Négociables, véhicules anciens et kilométrage manquant | 100 | 7,019 | 8,187 | 7,832 |
| P12 > 15 % (diagnostic) | 46 | 6,278 | 9,026 | 8,150 |

Les prédictions sur les annonces fixes sont identiques car l'architecture P13 ne modifie que le mécanisme négociable. Sur les segments négociables listés, B récupère une partie de la perte de A mais ne rejoint pas la référence. L'écart reste particulièrement grand pour les particuliers, les kilométrages manquants et les fortes remises.

## Conclusion et révision minimale

Le correctif minimal est de conserver l'initialisation B depuis A et d'augmenter son plafond d'itérations à 600 (ou d'arrêter sur les critères déjà définis si convergence avant cette limite). Sur ce pli, cela suffit à obtenir la convergence en 438 itérations, sans modifier l'architecture ou l'objectif. Le premier échec P13 est expliqué par la limite de 150 itérations.

La convergence numérique ne se traduit pas par un gain prédictif contre P12 sur ce pli. Conformément au périmètre demandé, le bilan s'arrête ici : les quatre plis restants ne sont pas lancés et aucune validation réservée n'est consultée. Les résultats complets et historiques d'optimisation sont dans les fichiers de ce dossier.
