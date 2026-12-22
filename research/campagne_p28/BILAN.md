# P28 · Bilan scientifique provisoire

**Statut · campagne incomplète.** Un seul des cinq plis externes est sauvegardé. Le budget d’exécution a été atteint avant la reconstruction externe du pli 2. Aucun candidat n’est validé. S9 reste la référence Kaggle à 3,01505. Aucun envoi, commit, ajout Git ou push n’a été effectué.

## Phase 0 · ce que S9 mesure

Le [contrôle sans entraînement](phase0.py) vérifie les empreintes du manifeste S9, l’alignement des cinq plis 220319 et les 3 000 valeurs du CSV. [Résultats](phase0.json). Le CSV est reproduit exactement à partir des trois séries archivées avec 50 % S8, 25 % P22 partagé et 25 % P25-bis.

Sur les 5 000 lignes d’apprentissage, la sélection interne de P25-bis utilise le prédicteur HGB de la branche A comme approximation de la recette complète. En développement, les alphas retenus varient selon le pli. Le mélange adaptatif P26 vaut 3,09403. Sur les données complètes, le minimum interne retient alpha 1,5, valeur de référence, et P25-bis reproduit S8 à 3,55 × 10⁻¹⁵ près. S9 envoyé équivaut donc à 75 % S8 et 25 % P22 partagé. Le score local correspondant à cette règle fixe est 3,0999196723, contre 3,1225931172 pour S8 et 3,1818014461 pour P22. Les deux scores locaux répondent à des procédures différentes.

Le contrôle établit la reproduction numérique du CSV depuis les sorties conservées. Il ne constitue pas un réentraînement indépendant des trois estimateurs complets. Aucun modèle historique n’a été modifié.

## Données et hypothèse H1

La cible contient 1 787 zéros, 542 valeurs exactement égales à 0,3 et aucune valeur strictement entre 0 et 0,3 sur 5 000 annonces. Les types présents sont `dealer` (2 043) et `private` (2 957). Les comparaisons historiques à `professional` de `kit/research_features.py` sont donc toujours nulles sur ces données. Les familles correspondantes n’étaient pas activées dans les chemins S8/P22 inspectés. P22 construit explicitement les interactions `dealer`/`private` avec les photos et le statut ferme. Les archives restent inchangées.

Pour une probabilité de zéro p₀ et une probabilité de 0,3 conditionnelle à une remise positive pₘ, L = p₀ + (1 − p₀)pₘ. La médiane de P22 vaut 0 si p₀ ≥ 0,5, 0,3 si p₀ < 0,5 ≤ L, puis le quantile de rang (0,5 − L)/(1 − L) dans la partie supérieure à 0,3. Le rang est interpolé sur les quantiles triés et bornés. Cela explique pourquoi multiplier une probabilité par une remise moyenne ne donne pas la médiane.

La décision H1 corrige le mélange fixe m par une fonction pénalisée de x = min(m,20)/10 et L − 0,25, sur les annonces négociables. Le témoin limité utilise seulement une constante et x. La correction minimise la perte absolue moyenne plus 0,01 fois la somme des carrés des coefficients. Elle est bornée à ±2 points. C’est une correction de décision apprise, distincte de la médiane de la distribution P22.

## Protocole et limites

Le [préenregistrement](PROTOCOLE.md) fixe les variantes, les seuils et l’évaluation. Les cinq plis externes sont ceux de 220319. Les modèles auxiliaires sont reconstruits dans les sous-apprentissages, les calibrations sont ajustées sur leurs prédictions hors pli et aucune réponse du pli externe ne sert au réglage. La calibration logistique des masses utilise C = 1. Les quantiles sont corrigés par les quantiles des résidus internes, puis triés et bornés. Les décisions comparées sont préfixées.

Pour limiter le coût, trois sous-plis initialement prévus ont été ramenés à deux avant consultation des résultats externes. Le premier passage a été interrompu avant de produire un pli externe. Le second a sauvegardé le pli 1 en 368,8 s. Il a atteint sa limite de 2 920 s pendant le pli 2, après ses sous-plis internes et avant la prédiction externe. La première tentative est estimée à environ 250 s, avec une marge de 270 s. La limite était vérifiée entre les étapes, sans interruption forcée d’un ajustement en cours. Les délais sont des temps écoulés, qui peuvent inclure une suspension de l'environnement. Le temps CPU exact et le détail temporel du pli interrompu ne sont pas disponibles. Aucun résultat du pli 2 n'a été sauvegardé.

Une erreur de décision a été trouvée après sauvegarde. La première version recalibrait aussi les prix fermes, contrairement à la règle H1. Les sorties brutes [sont conservées](analyse_brute.json), avec [le code exécuté](run_executed.py). La [version corrigée](run.py) et l’[analyse](analyse_partielle.py) rétablissent exactement S9 sur les prix fermes pour toutes les variantes. Cette correction déterministe ne nécessite aucun réentraînement. Les mesures ci-dessous portent sur cette règle corrigée.

## Résultats du seul pli externe complet

1 000 annonces, dont 753 négociables. La médiane P22 reconstruite concorde avec l’archive à 7,11 × 10⁻¹⁵ près. L’écart primal-dual maximal des corrections est de 7,76 × 10⁻⁹. Un gain positif est une diminution de MAE. [Mesures complètes par segment](mesures_partielles.csv) · [Calibration et complémentarité](analyse_partielle.json) · [Prédictions brutes](fold_1.npz).

| Variante | MAE | Gain sur S9 |
|---|---:|---:|
| S9 fixe | 3,28718 | 0 |
| Calibration des probabilités | 3,28582 | +0,00136 |
| Calibration des quantiles | 3,28873 | −0,00155 |
| Deux calibrations | 3,28856 | −0,00138 |
| Correction limitée sans L | 3,28016 | +0,00702 |
| Intégration de L brut | 3,27735 | +0,00983 |
| Correction limitée calibrée | 3,27788 | +0,00930 |
| Calibration et intégration | 3,27427 | +0,01291 |
| Mélange 50/50 avec S9 | 3,27974 | +0,00744 |

Le gain de l’intégration brute sur le témoin limité est de 0,00281. Celui de la combinaison sur le témoin limité calibré est de 0,00361. Le gain de la combinaison sur S9 dépasse 0,010 sur ce seul pli, mais reste inférieur à 0,03. Le pli isolé ne démontre aucune stabilité. La forte corrélation des résidus entre S9 et la combinaison, 0,99929, indique une faible diversité sur ce pli. Les signes diffèrent sur 17 annonces.

| Segment | n | MAE S9 | MAE combinaison | Gain |
|---|---:|---:|---:|---:|
| Négociables | 753 | 3,59879 | 3,58164 | +0,01715 |
| Professionnels négociables | 274 | 3,77290 | 3,76222 | +0,01067 |
| Particuliers négociables | 479 | 3,49919 | 3,47834 | +0,02086 |
| Anciens négociables sans km | 96 | 7,30356 | 7,28254 | +0,02102 |
| Km absent | 163 | 6,26668 | 6,25747 | +0,00922 |
| Km renseigné | 837 | 2,70694 | 2,69331 | +0,01363 |
| Prix fermes | 247 | 2,33722 | 2,33722 | 0 |

Les anciens sont définis par une année d’immatriculation ≤ 2011. Les segments se recouvrent. Les gains par tranche de L sont parfois négatifs, notamment −0,01466 pour 0,10 < L ≤ 0,25. Ces découpages restent descriptifs.

## Calibration et interprétation

Sur ce pli, le score de Brier de L passe de 0,13690 à 0,13670 après calibration. Parmi les probabilités L entre 0,4 et 0,6, la fréquence observée passe de 53,2 % sur 124 annonces à 44,5 % sur 137 annonces, pour une moyenne prédite proche de 49,5 % dans les deux groupes. Les groupes diffèrent après calibration. Pour le quantile médian de la partie supérieure à 0,3, la couverture passe de 48,8 % à 46,8 % sur 551 observations. La calibration n’améliore donc pas uniformément les diagnostics.

Un seul bloc externe interdit le bootstrap par plis prévu, les quatre plis favorables et le retrait successif d’un pli. Aucun intervalle corrigé fiable ni score OOF global sur 5 000 lignes n’est disponible. Les résultats ne remplissent pas les critères de sélection. Les partitions historiques sont déjà exploratoires et les apprentissages se chevauchent. Le champ `seller_id` reste présent dans les prédicteurs sources du pipeline historique, tandis que `id`, `discount` et `n_messages` sont exclus des prédicteurs. Aucun identifiant individuel n’est affiché ni utilisé pour un bootstrap. Un découpage aléatoire peut partager des vendeurs entre train et validation.

## Décision

Conserver S9. La combinaison H1 mérite au plus le statut de piste exploratoire. Pour poursuivre, obtenir une nouvelle autorisation de calcul et préenregistrer une reprise qui sauvegarde chaque sous-pli, avec un budget adapté. Ne pas consulter 8173 ou 9029. H2 et H3 n’ont pas été lancées.
