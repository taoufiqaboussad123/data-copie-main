# P27 · Feuille de route soumise à décision

[Rapport](RAPPORT.md) · [Synthèse](SYNTHESE.md)

**Statut au 15 décembre 2026.** Propositions uniquement. Les noms H1 à H3 identifient des hypothèses. Aucun lancement ni engagement de calcul.

## Priorités

Classement par gain potentiel pondéré par les preuves et le coût. En potentiel brut, H2 a davantage d'ambition que H1. Les durées visent cinq plis de développement, sur la machine du projet, hors éventuelle confirmation. Ce sont des ordres de grandeur fondés sur les 14,5 minutes de P22 et les 13,3 minutes de l'exécution terminée de P25. Les coûts de calcul des sous-plis dominent.

| Rang | Hypothèse | Ampleur plausible | Preuves motivant le test | Originalité dans NHXDS | Coût | Surajustement | Reproduction |
|---|---|---|---|---|---|---|---|
| 1 | H1 · Décision médiane conditionnelle | Petit gain | Fortes pour le diagnostic, gain non vérifié | Élevée | 30–55 min | Modéré | Facile si les prévisions internes sont archivées |
| 2 | H2 · Concession positive censurée ou séparée | Structurelle | Intermédiaires | Élevée | 15–35 min | Modéré | Moyenne |
| 3 | H3 · Inverser la relation entre prix et concession | Structurelle, incertitude haute | Exploratoires | Très élevée | 20–45 min | Élevé | Moyenne |

Aucune de ces estimations ne constitue une promesse de MAE. La réduction locale nécessaire à 2,70 est de 0,39992 point. Les données actuelles ne démontrent pas l'existence d'une telle réserve.

## H1 · Utiliser les probabilités au moment de décider

**Intuition.** Deux annonces évaluées à 7 % peuvent avoir des distributions différentes. Si la probabilité d'une concession minime est haute, une partie du montant prévu par S8 pourrait être excessive. Le 75/25 oublie cette probabilité.

**Indices.** Les [gradients de MAE](gradient_plis.csv) changent de signe de façon répétée entre L ≤ 0,10 et 0,25 < L ≤ 0,50. L'oracle des cinq décalages n'a que 0,01705 point de marge globale. Une grille croisée avec la prédiction donne 0,04536, avec des cellules très petites. Il faut imposer une fonction de faible dimension.

**Modèle.** Conserver S9 fixe comme point de départ m. Pour les négociables seulement, x = min(m,20)/10 et l = L−0,25. Ajuster une déviation d = β₀ + β₁x + β₂l + β₃xl. Minimiser la moyenne de |Y−m−d| + 0,01‖β‖², pénalité appliquée une seule fois à l'objectif moyen. Borner d à ±2 points à l'inférence, puis la remise à [0,100]. Garder les prix fermes inchangés. Les constantes sont des choix prospectifs à figer, sans recherche de seuils. Une régression médiane pénalisée à quatre coefficients suffit.

**Protocole et témoins.**

1. Dans chacun des cinq apprentissages externes, créer trois sous-plis nouveaux. Reconstruire S8 et P22, y compris tous leurs auxiliaires, sur chaque sous-apprentissage. Conserver m, L, les deux masses et les deux sorties. Les OOF des autres plis externes sont interdites pour cet ajustement.
2. Estimer la déviation complète et le témoin limité à β₀ + β₁x sur les mêmes sorties internes. Utiliser un solveur convexe déterministe, vérifier convergence et stabilité des signes.
3. Comparer au S9 fixe externe et au témoin limité. Conserver les prédictions de base archivées comme sorties externes seulement si le découpage et les empreintes coïncident. Mesurer le gain additionnel de L à niveau de score comparable et les contributions par tranche.
4. Si l'on souhaite diagnostiquer P22, conserver ses quantiles avant et après tri. Ne pas modifier simultanément les têtes de P22 durant H1.

**Abandon.** Arrêter si le gain sur S9 est inférieur à 0,010, si l'effet supplémentaire sur le témoin limité est nul ou négatif, ou si le signe global disparaît dès qu'un pli est retiré. Même un succès reste un candidat de petit gain. Le seuil réduit sert à décider d'une confirmation, sans remplacer le critère historique d'une avancée structurelle.

**Coût.** 30–55 min, dont la majorité pour les 15 reconstructions internes. Une archive correctement imbriquée permettrait de refaire le diagnostic à coût négligeable. Aucun gain revendiqué à partir d'un calibrage direct des 5 000 résidus.

## H2 · Tester si 0,3 % est un plancher d'observation

**Intuition.** Une remise positive latente de 0,1 ou 0,2 pourrait apparaître à 0,3. Une autre explication est une concession symbolique choisie indépendamment. P22 peut apprendre chaque partie séparément, au prix d'une forte variance près des seuils. Il faut confronter les deux mécanismes à représentation identique.

**Indices.** À composition partiellement comparable, Casablanca et Marrakech ont des taux de zéro presque identiques mais des fréquences de 0,3 éloignées de 14,4 points. La rareté de 0,4 à 1,5 dans les cohortes anciennes peut contredire un plancher universel. La [couverture au quantile demandé](queue.csv) est trop forte de 13,2 et 11,5 points sur deux tranches consécutives. Ce diagnostic justifie une expérience sur toute la distribution positive.

**Modèle et nouveauté.** Conserver la probabilité p₀ de P22 pour isoler le changement. Sur Y > 0, définir une concession latente Z et une fonction de répartition cumulative

**F(z | X) = logistique((h(z) − η(X)) / exp(s(X))).**

h est croissante et linéaire par morceaux aux bornes 0,35, 1,5, 3, 5, 8, 12, 18, 25 et 40, extrapolée à pente positive. Fixer h(5)=0 et h(12)=1 pour lever les ambiguïtés de position et d'échelle. Imposer des pentes positives. Pour Y = 0,3 la contribution de vraisemblance est F(0,35). Pour Y > 0,3 elle est F(Y+0,05)−F(Y−0,05). Traiter les arrondis à la frontière comme une convention explicite. Borner l'inversion finale à [0,100].

Utiliser pour η des fonctions additives linéaires par morceaux de A, B, écart de marché, année et log-km, des effets de ville, vendeur, statut ferme, photos et entretien, ainsi qu'une interaction A × km absent. Pour s, limiter les termes à année, absence de km et statut ferme. Centrer et standardiser dans le train, omettre une modalité par catégorie. Borner s entre −2 et 2. Régulariser les coefficients et les changements de pente par une pénalité quadratique fixe de 0,001 sur la perte moyenne, sans pénaliser les constantes. Consigner l'ordre des variables et les conventions de spline.

La médiane complète vaut zéro si p₀ ≥ 0,5. Sinon inverser F au rang (0,5−p₀)/(1−p₀), avec plancher 0,3. P14 imposait des composantes logistiques tronquées avec atomes libres. P22 sépare les masses et neuf quantiles. Ici le plancher dépend de la même loi que le montant et h apprend une forme commune souple.

**Protocole et témoins.** Réutiliser les p₀ OOF partagés P22 sur les plis correspondants. Pour chaque apprentissage, reconstruire A, B et marché hors pli. Comparer la variante censurée à une version utilisant pₘ de P22 et la même famille de distribution conditionnée à Z > 0,35, avec vraisemblance divisée par 1−F(0,35). Cette dernière place une masse séparée à 0,3. Mesurer chaque variante seule contre P22 et en remplacement de ses 25 % contre S9 fixe. Le contraste principal est S9 fixe contre S8 à 75 % et la variante censurée à 25 %. Rapporter calibration, MAE, couverture et fréquence d'extrapolation. Vérifier que la réutilisation des sorties ne transmet aucune cible externe.

**Abandon.** Arrêt technique si l'ordre des quantiles, l'identification ou la convergence échoue. Abandon du mécanisme commun si sa MAE n'améliore pas le témoin séparé ou si le gain n'existe qu'en vraisemblance. Aucune promotion si le contraste principal échoue au protocole commun.

**Coût.** 15–35 min si les probabilités archivées sont réutilisées sur 220319. Réserver davantage pour une reconstruction complète. Le risque principal est de transformer une concentration réelle de concessions symboliques en un artefact de censure.

## H3 · Le prix comme indice sur la négociation, sans reconstruire les km

**Intuition.** Un prix bas peut indiquer une valeur faible ou une marge de négociation faible. L'absence de kilométrage change la manière dont le prix renseigne sur ces deux possibilités. Estimer d'abord une valeur unique oblige à résumer cette ambiguïté.

**Indices.** Dans les [strates comparables](contrastes.csv), l'absence de km augmente la MAE de 1,98 point mais modifie le signe moyen de seulement −0,003. Les [paires](paires.csv) suggèrent que la différence de remise varie selon le positionnement relatif du prix. P11 imputait des scénarios de km. P18 exigeait plusieurs comparables. P19 corrigeait une moyenne de prix et P23 rétrécissait une marge. Cette expérience ne nécessite ni estimation du kilométrage caché ni voisin exact.

**Modèle.** Poser U = log(prix normalisé), M = indicatrice d'absence km et X = variables véhicule, vendeur et annonce hors prix. Pour des classes ordonnées K de remise, appliquer

**Pr(K=k | U,X,M) ∝ Pr(K=k | X,M) × f(U | K=k,X,M).**

Utiliser les classes {0}, {0,3}, ]0,3, 3], ]3, 6], ]6, 10], ]10, 15], ]15, 22] et au-delà. Estimer le premier terme par régression ordinale à seuils croissants avec indicatrice de zéro séparée. Pour le second, prendre une loi de Student à cinq degrés de liberté sur U, avec position commune par marque, modèle, année et caractéristiques techniques, puis décalage pénalisé propre à la classe, autorisé à varier avec M. Deux dispersions selon M. Fixer le décalage de la classe zéro à zéro. Rétrécir les effets de modèles vers leur marque et les écarts par M vers zéro. Ajuster les pénalités uniquement en interne si nécessaire, grille de deux valeurs maximum. Ne jamais mettre dans X une fonction du prix, une marge supervisée ou une statistique de cible non reconstruite.

**Protocole.** Commencer sur tous les négociables en partageant les effets, conserver la sortie S9 pour les fermes. Les classes réalisées servent d'étiquettes et à apprendre les densités dans le train uniquement. En validation, calculer toutes les vraisemblances de classes sans connaître K. Normaliser en log, puis inverser la distribution en conservant les deux masses et la répartition empirique intra-classe du train. Tester la sensibilité aux extrêmes de prix. Évaluer la MAE globale et sur les 492 anciens négociables sans km.

**Témoins.** Même distribution a priori sans vraisemblance de prix, version avec décalages identiques quel que soit M, puis S9 fixe. Contraste principal prédéfini, moyenne 50/50 de S9 et du modèle inverse sur les négociables contre S9. Ne pas diriger vers le nouveau modèle les groupes favorables après inspection.

**Abandon.** Arrêter si le rapport de vraisemblance n'améliore pas le témoin sans prix, si M n'aide pas le segment prévu et détériore le global, ou si l'effet repose sur les seules classes extrêmes. Si moins de 0,03 de gain global, classer au mieux comme candidat secondaire. Le risque majeur est une distribution du prix trop mal spécifiée pour distinguer l'état du véhicule et la négociation. L'identité de Bayes ne crée aucune information.

**Coût.** 20–45 min. Ce calcul est indépendant des anciens auxiliaires, à l'exception des sorties du témoin.

## Règles de décision avant tout calcul

1. **Geler le protocole.** Une seule piste à la fois. Écrire le contraste principal, la règle de repli, les graines, le budget, les données, les empreintes et le seuil avant calcul. Commencer par H1. Aucune obligation de poursuivre si le diagnostic échoue.
2. **Développement.** Garder 220319 pour les comparaisons appariées et l'économie de calcul. Ce découpage reste exploratoire. Chaque sélection est propre au train externe. Ne jamais construire une validation interne en prenant simplement quatre blocs d'OOF externes dont les estimateurs ont vu le cinquième. Aucun arrêt collectif utilisant les autres trains externes.
3. **Bilan.** MAE globale en priorité. Publier les cinq différences appariées, les gains en excluant un pli à tour de rôle, les contributions et les résultats par vendeur professionnel/particulier, statut ferme, année, présence km et tranche de L. Si l'interdiction d'accéder aux identifiants demeure, ne pas reconstruire de groupes vendeurs. Présenter la sensibilité par pli sans l'appeler IC indépendant. Un bootstrap par vendeur exigerait une autorisation distincte ou des blocs anonymes autorisés. Les IC historiques ne sont pas transférables.
4. **Sélection.** Au moins quatre plis favorables, gain positif après retrait de chaque pli et seuil global de 0,03 pour une avancée structurelle ou 0,010 pour H1. Ne pas retenir de recette si un groupe de plus de 500 observations perd plus de 0,05 sans justification décidée avant calcul. Les seuils sont des règles de gestion proposées. Avec plusieurs contrastes et si une inférence par blocs devient autorisée, utiliser des intervalles simultanés sur les contrastes prévus. Aucune décision fondée sur le public.
5. **Confirmation uniquement sur autorisation explicite.** Figer un seul challenger et le 75/25. Comparer aux mêmes plis S8 pour vérifier aussi le gain propre de S9. Demander une seule ouverture des deux découpages réservés, sans retouche. Geler au préalable le sens attendu du gain sur chaque découpage et le seuil moyen. Comme les mêmes 5 000 annonces reviennent, agréger les différences de perte par annonce avant toute inférence autorisée. En cas d'échec, conserver S9 et déclarer la confirmation consommée.
6. **Reproductibilité.** Dossier neuf, durée réelle, état de l'environnement, prédictions intermédiaires et finales, estimateurs sérialisés et test de rechargement. Toute éventuelle soumission exige une autre autorisation.
