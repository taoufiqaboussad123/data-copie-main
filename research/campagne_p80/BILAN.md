# P80 — Diagnostic de la sous-population P78

## Conclusion

Le groupe exploratoire compte 49 annonces du train. Sa MAE S11 OOF vaut
**4,77259**. Le décalage médian rétrospectif réduit cette MAE à 4,49642 sur
les mêmes 49 lignes, soit seulement **0,00271 point global**. Ce résultat
optimiste ne constitue pas une validation. Ne pas modifier S11 sur cette base.

## Règle observable

Prix négociable (`price_firm=0`), année 2009 à 2011 incluse, kilométrage
absent, et A > 0,15. A = log du prix affiché normalisé moins la prédiction
Ridge hors pli du log-prix affiché. Le seuil correspond à un prix supérieur
d'environ 16,2 % à cette référence estimée. Ce n'est pas une valorisation
intrinsèque mesurée. La règle ne lit pas la remise de l'annonce.

Pour le train, les A proviennent de P36 sur les plis 220319. Pour appliquer
exactement cette règle au test, il faudrait les A de la recette finale.
Les archives de prédictions S8/S9/S11 examinées ne contiennent pas ce vecteur
de référence identifié. La branche nommée A dans S8 est une prédiction de
remise, pas cette variable. Aucun auxiliaire n'a été réentraîné.

## Caractéristiques

- Années 2009 / 2010 / 2011 : 19 / 19 / 11 annonces.
- 34 particuliers, 15 professionnels. 19 marques et 42 modèles distincts.
- Villes les plus fréquentes : Casablanca 10, Rabat 8, Tanger 8,
  Marrakech 5, Agadir 5, Kénitra 4. Quatre autres villes totalisent 9 lignes.
- Prix médian 74 500 MAD, quartiles 56 500 et 107 000, étendue
  30 500–373 500. A médian 0,28369.
- Remise médiane 10,2 %, prédiction S11 médiane 11,63 %. Ces deux médianes
  ne donnent pas la médiane des résidus appariés.

## Erreurs et incertitude

Résidu = remise observée moins S11. Une valeur négative indique une
surprédiction. Moyenne **−1,70573**, médiane **−2,32384** point. Les MAE
des cinq plis sont 4,36454 / 4,20685 / 6,45000 / 5,46426 / 3,03971,
sur 9 / 8 / 8 / 15 / 9 lignes. Les médianes résiduelles sont
−0,59536 / +0,62820 / −3,91285 / −3,65727 / −2,04072.
Le signe négatif sur cinq plis rapporté dans P78 concernait le **contraste
avec le reste des 492 annonces**, pas le résidu absolu de chaque pli.

Bootstrap descriptif par vendeur, 5 000 tirages, groupe sélectionné et
prédictions fixés. IC 95 % MAE [3,81953 ; 5,85962], moyenne du résidu
[−3,24625 ; 0,00314], médiane [−3,65727 ; 0,36103]. Ces intervalles ne
corrigent pas la sélection du groupe.

## Gain potentiel et limites

Une correction parfaite de ces 49 lignes, sans toucher les autres,
éliminerait au plus 0,04677 point de MAE globale sur ces OOF. Ce plafond
arithmétique suppose de connaître chaque remise. Il ne mesure pas un gain
réalisable. Le décalage constant égal à la médiane des résidus, appliqué
aux mêmes lignes avec bornage à [0,100], donne 4,49642 de MAE et 0,27617
de gain dans le groupe. C'est une illustration rétrospective, sans évaluation
hors échantillon d'une correction. Aucun modèle n'est ajusté ou conservé.

## Test officiel

103 annonces test satisfont les conditions observables hors A. Le nombre
exact satisfaisant A > 0,15 est **inconnu** sans la référence finale.
La borne certaine est 0–103. En transférant les fréquences de A > 0,15 du
train éligible (185 lignes), les projections descriptives donnent 28,1
par année, 27,8 par année × vendeur, 26,3 par année × vendeur × tranche de
prix. Ce ne sont pas des décomptes observés. Les fréquences OOF peuvent
différer de celles du modèle entraîné sur tout le train et le test peut
présenter un décalage de distribution. Aucune cible test n'a été lue.

## Risque de sélection

P78 a examiné 98 lignes de contrastes dans 11 dimensions, dont 28 avec au
moins 40 observations et cinq plis comportant au moins huit observations
du groupe et du complément. Une seule de ces 28 lignes présente le même
signe de contraste résiduel sur cinq plis. Ce comptage est descriptif,
sans correction de multiplicité. La règle 2009–2011 / A élevé a été
remarquée après lecture des résultats. Les nombreux essais P0–P79 et
la réutilisation des plis augmentent encore le risque de sélection fortuite.
Les 49 lignes ne constituent pas une confirmation indépendante.

## P74

La recherche locale des noms de fichiers et mentions P74 dans les archives
de recherche n'a retrouvé aucun bilan autonome ni résultat d'exécution
attribuable à P74. [P75](../campagne_p75/BILAN.md) et
[P76](../campagne_p76/BILAN.md) signalaient déjà cette lacune.
On ne peut confirmer ni une exécution ni un score. P74 n'a pas été relancée.

## Reproduction

[Protocole](PROTOCOLE.md) · [Script](diagnostic.py) ·
[Résultats détaillés](results.json).
Depuis la racine, exécuter `.venv-windows\\Scripts\\python.exe -B -X utf8 research/campagne_p80/diagnostic.py`.
Seules les données officielles et les OOF de développement sont utilisées.
Aucune soumission, opération Git ou utilisation des partitions de confirmation.
