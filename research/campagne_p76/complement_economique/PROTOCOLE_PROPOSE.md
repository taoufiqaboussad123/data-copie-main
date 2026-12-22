# Complément P76 · Protocole proposé, non exécuté

[Diagnostics](BILAN.md) · Décision requise avant tout entraînement.

## Question prioritaire H2

À prix relatif et composition technique comparables, une fréquence locale inhabituellement élevée d'offres moins chères aide-t-elle à prédire la **médiane** de remise ? Les diagnostics justifient au plus un test de faible dimension. Ils ne justifient ni un grand balayage d'hyperparamètres ni une nouvelle soumission.

### Candidat et témoins

1. **T0** est S11 figé sur les mêmes lignes.
2. **T1** teste le positionnement général. Sur les annonces éligibles uniquement, estimer une déviation médiane de faible dimension autour de S11 avec intercept, score S11, rang hors ville, écart au log-prix médian hors ville et log du nombre de références locales. Les autres annonces, y compris les prix fermes, gardent S11. Ce témoin distingue un effet de prix général d'une information liée à la ville.
3. **T2** ajoute à T1 le seul excès local de part strictement moins chère Δ et son interaction avec le rang extérieur centré à 0,5. Pas de cumul de Δ avec le rang local presque équivalent. L'interaction constitue la justification nouvelle face au plafond de 0,000259 point des décalages par trois tranches. Pas de sélection de zones après lecture de la cible.
4. **Témoin négatif** remplacer la part locale par celle de m offres choisies sans prix ni remise dans les autres villes, avec une graine prédéfinie. Utiliser le complément extérieur sans recouvrement comme terme de comparaison. Limiter ce contraste aux cas avec au moins m + 10 références extérieures et appliquer le même filtre à T2. Si le témoin atteint le même gain, la lecture en termes de concurrence locale perd sa justification. Le contrôle descriptif de taille égale de P76 ne remplace pas ce futur test.

Fixer la définition fonctionnelle et exiger deux km disponibles à ±40 000, cinq références locales, deux vendeurs et dix offres hors ville, prix fermes inclus dans les alternatives. Aucun autre choix de rayon ou de distance. Ne pas appeler cet ensemble « stock disponible ». Les annonces du même mois ne donnent qu'une sensibilité secondaire.

### Séparation stricte

- Cinq plis externes de développement 220319, jamais les confirmations. Avant calcul, geler la liste des variables, l'exclusion du vendeur, les paramètres, les coûts et le critère de décision. Ne pas utiliser la cible du test, les messages ou des offres du test pour bâtir un marché.
- Dans chaque train externe, produire trois blocs internes entièrement hors apprentissage. Refaire S11 et ses auxiliaires avec les deux blocs internes restants, et reconstruire les références de concurrence depuis ces mêmes blocs uniquement. Si des archives existent, les réutiliser seulement sur preuve d'identité exacte des indices et de la provenance. **Ne pas prendre quatre morceaux de l'OOF externe pour entraîner la correction.** Les modèles qui les ont produits peuvent avoir vu la cible du cinquième morceau.
- Les transformations de T1 et T2 sont apprises sur les sorties internes réunies. Standardiser les colonnes continues sur ce seul ensemble. Minimiser la perte absolue moyenne des résidus plus 0,01 fois la somme des carrés des pentes. Intercept non pénalisé. Limiter la déviation à ±2 points puis la remise à [0,100]. Fixer la même règle dans les deux bras. Aucun réglage sur le pli externe.
- Pour chaque validation externe, S11 archivé est le témoin si son empreinte et son alignement concordent. Toutes les références de concurrence sont calculées depuis les 4 000 lignes du train externe, hors vendeur. Geler les résultats avant de remettre les cibles pour le score. Le nombre d'alternatives dépend de la taille d'apprentissage. Comparer les couvertures interne/externe et consigner les replis.
- Un pilote technique limité à un sous-ensemble **interne** du premier train vérifie mémoire, temps et parité. L'estimation initiale est de 45–90 min CPU pour une reconstruction complète, dominée par les apprentissages imbriqués de S11. Si le pilote projette plus de 90 min, arrêter et présenter le coût avant poursuite. Les statistiques P76 n'ont consommé aucun de ces entraînements.

### Décision à préenregistrer

Contraste économique principal T2 contre T1. Contraste de décision T2 contre T0. Publier les cinq écarts de MAE, la MAE globale sur les 5 000 annonces, la MAE des éligibles et les résultats par statut, ville et taille de marché. Comme la couverture actuelle représente 1 260/5 000, gagner 0,01 point global demanderait environ 0,040 par annonce éligible sans changement ailleurs.

Un résultat ne mérite une confirmation que si le gain global atteint 0,010 contre T0, 0,005 contre T1, et reste positif sur au moins quatre plis pour chaque contraste. Vérifier le retrait successif des villes, le témoin négatif et les intervalles appariés par vendeur et par bloc spatial, en corrigeant les deux contrastes principaux pour multiplicité. Si les incertitudes couvrent zéro, classer le résultat comme incertain. Les seuils proposés servent à décider d'un éventuel contrôle indépendant, sans garantie Kaggle.

**Arrêt** si l'amélioration provient uniquement de T1, si le résultat disparaît hors d'une ville, si le témoin négatif fait aussi bien ou si le pilote n'est pas reproductible. Une amélioration de la fréquence des zéros sans gain de MAE ne suffit pas.

## Sort des autres hypothèses

- **H1** reste bloquée au niveau de l'identification de la sélection des ventes. Ne pas créer de pseudo-invendus, ni transformer les zéros en cibles absentes. Le modèle en deux parties de P22 est déjà un témoin de la sélection des montants positifs.
- **H3** reste une analyse descriptive. Si elle est réouverte sur autorisation, comparer les niveaux bruts puis les mêmes niveaux plus les écarts de présentation sur des requêtes identiques, sans mélanger le test avec H2. Reconstruire les attentes dans chaque sous-pli. Abandonner si le signal porte seulement sur la taille de l'erreur. Pas d'entraînement recommandé au vu des résultats présents.
- **H4** reste non identifiée. Documenter uniquement les équivalences observables. N'interpréter aucun coefficient comme un pouvoir de négociation sans restrictions indépendamment justifiées.

Aucune campagne, ouverture des réserves ou soumission autorisée par ce document.
