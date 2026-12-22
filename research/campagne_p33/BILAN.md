# P33 · recherche descriptive de signaux

## Décision

P32 est clôturée. S9 reste la référence à **3,09992** en OOF et **3,01505** sur Kaggle. P33 n’a entraîné aucun modèle. Les trois pistes ci-dessous sont des hypothèses à tester après autorisation. Aucune amélioration de MAE n’est démontrée.

## Données et méthode

Les analyses portent sur les 5 000 lignes du train officiel et les prédictions S9 déjà archivées sur les cinq plis 220319. L’ordre des identifiants, les plis et l’empreinte du train ont été contrôlés. Les partitions 8173 et 9029 n’ont pas été utilisées. Les statistiques descriptives de prix par marque-modèle utilisent ici tout le train et ne sont pas des prédictions hors pli. Une future transformation de ce type devra être reconstruite dans chaque apprentissage.

L’erreur signée vaut remise observée moins prédiction. Les groupes peuvent se recouvrir. Les différences de MAE et de médianes ne prouvent aucun effet causal. Les seuils descriptifs sont exploratoires. [Résumé](summary.json) · [Segments](segments.csv) · [Contrôles](supplement.json) · [Profils](error_profiles.csv) · [Stabilité](profiles.json).

## Historique et limites de nouveauté

P4 a déjà testé des termes de version et interactions marque–terme, avec un gain de −0,02979 sur deux plis. Des longueurs et puissances textuelles étaient aussi incluses. P1 a testé les résumés d’équipement, dont le nombre d’options et la sécurité. Les options brutes restent disponibles. P18 a testé des différences entre véhicules appariés et P19 une correction de prix liée au kilométrage absent. P23 a testé une valorisation hiérarchique avec incertitude. P32 a exploité A/B et les prix économiques explicites avec CatBoost. Aucun de ces résultats ne démontre l’intérêt des nouvelles interactions proposées.

[P4](../campagne_p4/BILAN.md) · [P1/P2](../campagne_01/RAPPORT.md) · [P18](../campagne_p18/BILAN.md) · [P19](../campagne_p19/BILAN.md) · [P23](../campagne_p23/PROTOCOLE.md) · [P32](../campagne_p32/BILAN.md).

## 1. Cohérence technique de la version

**Potentiel relatif élevé, originalité moyenne à élevée, coût faible.** La version manque sur 1 668 lignes. Les 3 332 versions présentes donnent 2 971 chaînes distinctes. Les noms bruts sont donc très rares. La recherche de texte générique a déjà échoué dans P4.

Une extraction décimale fixe trouve 2 769 cylindrées candidates. Sur ces lignes, 35 diffèrent de la cylindrée structurée normalisée de plus de 0,15 L. Parmi 2 937 versions et nombres de portes comparables, 535 diffèrent. Pour les marqueurs de boîte, 448 divergences apparaissent sur 1 187 comparaisons. Les 923 comparaisons carburant n’ont aucune divergence avec le lexique choisi. Ces règles peuvent se tromper sur des noms de finition, des unités ou des libellés. Une divergence ne prouve pas une erreur de saisie.

Sur les négociables, S9 obtient 3,258 de MAE pour les versions comparables cohérentes (1 775), 3,643 pour celles avec divergence (708) et 3,606 pour les versions absentes (1 295). Les 16 restantes ne sont pas comparables. Pour les portes, la différence brute de MAE divergence moins accord vaut 0,765. Après comparaison dans des strates année ancienne, quartile de prix, km absent et vendeur, elle vaut +0,326 sur 2 037 lignes avec au moins cinq de chaque côté par strate. Le signe varie selon le pli. Pour la boîte, la différence ajustée vaut −0,129. Le signal reste incertain.

**Hypothèse.** Des écarts structurés entre texte et champs techniques signalent une information utile que les catégories brutes ne captent pas. Tester d’abord les valeurs extraites et leur disponibilité, puis ajouter séparément les écarts et indicateurs d’accord. Ne pas remplacer les champs officiels par le texte.

## 2. Position technique du prix et usage

**Potentiel relatif moyen, originalité moyenne, coût faible à moyen.** Parmi les négociables anciens avec km connu et au moins dix lignes du même couple marque-modèle, le groupe à prix par litre supérieur ou égal à la médiane du modèle et faible intensité kilométrique compte 128 lignes. Sa MAE est 4,137 et son résidu médian +1,169. Le groupe inférieur compte 455 lignes, MAE 3,754 et résidu médian −0,189. Le résidu médian du premier groupe est négatif sur un pli sur cinq. L’intensité est ici `km/(2019−année)` avec dénominateur au moins 1. C’est un indicateur approximatif, sans date de vente.

**Hypothèse.** L’interaction entre position du prix par litre, âge relatif et usage pourrait apporter un signal résiduel. La Ridge économique et P23 utilisent déjà des caractéristiques techniques. P19 traitait surtout l’absence de km. Tester spécifiquement l’interaction avec l’usage renseigné, en séparant l’effet du ratio de celui de l’interaction. La médiane de référence ci-dessus est descriptive et peut confondre années, motorisations et finitions.

## 3. Répartition des équipements en ensembles

**Potentiel faible à moyen, originalité moyenne, coût faible.** Les 16 options donnent 1 442 signatures distinctes, dont 1 075 observées une seule fois. Pour 3 120 des 3 794 négociables, la signature exacte est absente du train du pli au niveau marque-modèle. Même au niveau global, 897 signatures de négociables sont absentes du train correspondant. Une signature exacte serait donc trop fragmentée.

Le limiteur et le régulateur sont présents ensemble sur 1 531 lignes, corrélation 0,787. Après comparaison à nombre d’options, classe d’année et vendeur identiques, la différence pondérée des médianes de résidus entre présence conjointe et autres cas vaut −0,247 sur 1 554 lignes. Les signes varient selon les cinq plis. Pour ABS–ESP, le contraste analogue est proche de zéro (−0,004). La redondance est visible, l’utilité pour la remise reste à établir.

**Hypothèse.** Quelques groupes d’équipement peuvent résumer une configuration mieux que le compte total. Tester des groupes fixes plutôt qu’une identité de signature. Cette piste est la moins prioritaire et peut être abandonnée rapidement.

## Où se concentrent les erreurs

Les 250 plus grandes erreurs absolues ont une remise médiane de 19,75 % contre une prédiction médiane de 4,114 %. S9 sous-estime la remise dans 85,2 % de ces cas. Elles comprennent 160 négociables et 90 prix fermes. Les 492 négociables anciens sans km ont une MAE de 6,539 et représentent 20,76 % de l’erreur absolue totale. Les 816 annonces sans km représentent 29,75 % de cette erreur. Ce sont des groupes difficiles, sans preuve que les nouvelles variables réduiront leurs erreurs.

## Protocole proposé après autorisation

Utiliser S9 et ses poids figés. Modifier seulement la branche A de S8, qui pèse 37,5 % dans S9. La prédiction candidate serait `S9 + 0,375 × (A_modifiée − A_originale)`. Vérifier d’abord la parité de la branche originale et des poids sur un pli. Reconstruire les auxiliaires et les trois sous-plis du correcteur dans chaque apprentissage, avec les mêmes graines que S8. Les autres branches restent archivées.

1. **Version** — règles de parsing figées ci-dessus, valeurs absentes et indicateurs d’accord. Comparer original, extraction seule, puis extraction avec écarts. Aucun remplacement de donnée.
2. **Prix et usage** — calculer le prix normalisé par litre relativement à la médiane marque-modèle, repli marque puis global si moins de dix comparables. Références des lignes d’apprentissage hors pli. Comparer ratio seul, puis interactions avec âge et intensité kilométrique, avec indicateur de km absent.
3. **Équipements** — groupes fixes sécurité, aides à la conduite, confort, numérique, extérieur selon les colonnes officielles. Comparer comptes par groupe et ajout de présences conjointes aux résumés existants. Ne pas utiliser les signatures exactes.

Faire un écran sur deux plis prédéfinis, puis évaluer les pistes retenues sur les cinq plis 220319. Ces plis sont déjà explorés. Rapporter MAE appariée, gains par pli et par segment, intervalle bootstrap par vendeur corrigé pour les variantes. Critères proposés gain ≥ 0,03, au moins 4/5 plis favorables et borne corrigée positive. Aucune sélection sur les partitions réservées. Une confirmation sur des partitions nouvelles nécessitera un accord distinct.

Coût futur indicatif par hypothèse, environ 2 à 5 minutes pour deux plis et 5 à 12 minutes pour cinq, selon la reconstruction des auxiliaires et du correcteur. Ces durées sont des estimations tirées des coûts historiques, sans pilote exécuté ici. Prévoir un plafond et arrêter si le coût dépasse le budget autorisé.

Reproduire les analyses descriptives avec `python -B -m research.campagne_p33.analyze`, puis `research.campagne_p33.supplement` et `research.campagne_p33.profiles` avec `python -B -m`. Aucun entraînement, envoi Kaggle ou opération Git.
