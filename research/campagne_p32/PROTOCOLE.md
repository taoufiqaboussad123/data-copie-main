# P32 · CatBoost économique

## Préenregistrement

Référence S9 effective = 75 % S8 + 25 % P22 partagé, OOF archivées sur KFold 220319. Cinq plis externes identiques. Les réserves 8173 et 9029 restent interdites. Données officielles uniquement, aucune recherche Internet. P31 est clôturée sans promotion. Ses mélanges 75/25 avec P29 masse et tronqué restent secondaires.

## Hypothèse et comparaisons

Les catégories natives de CatBoost peuvent mieux partager l'information entre modalités rares. Le témoin HGB et CatBoost OneHot reçoivent la même représentation économique. CatBoost natif reçoit les mêmes colonnes avant encodage OneHot, avec catégories natives. Les caractéristiques proviennent de `p22.features`, qui normalise les unités et construit le prix de marché LightGBM, le prix net Ridge et A/B, ainsi que les interactions vendeur. Les auxiliaires sont reconstruits dans chaque train. `n_messages`, la cible et leurs dérivés ne sont jamais des entrées. Les prix fermes prédisent zéro selon la règle historique des experts.

Comparer S9, HGB quantile 0,5 sans correcteur, CatBoost MAE OneHot et CatBoost MAE natif, puis les mélanges natifs 75/25 et 50/50 avec S9. Le témoin HGB est une seule branche, pas S8. CatBoost utilise 500 itérations, 4 threads CPU, profondeur, taux et L2 dans quatre configurations préfixées `(4,.05,5)`, `(6,.03,5)`, `(6,.05,10)`, `(8,.03,10)`. Pas de grille cartésienne. La sélection sur deux plis internes utilise uniquement CatBoost natif et la MAE globale, égalités départagées par l'ordre. Le même réglage sert à OneHot et natif. Les plis internes sont KFold, graine 320000 + numéro du pli externe.

Pilote 80/20, graine 320001, dans le premier train externe uniquement. Il mesure le coût et compare un correcteur HGB de résidus au natif fixe `(6,.05,5)`. Pour le correcteur, les prédictions d'apprentissage sont obtenues sur trois sous-plis avec reconstruction complète des auxiliaires. Autoriser cette variante si le gain interne atteint 0,02 et si le coût projeté reste sous le budget. Sinon ne pas la calculer sur les plis externes. Ce choix de famille est exploratoire, le pilote recouvre des observations évaluées dans d'autres plis. Aucun score externe ne sert à choisir les paramètres.

Pour la variante éventuelle, les sous-plis du correcteur reconstruisent les auxiliaires et ajustent CatBoost avec les paramètres sélectionnés dans le train externe. Cela ne fournit pas une validation indépendante de la sélection du correcteur. Toutes les transformations sont ajustées sur les trains correspondants. Les cibles externes ne sont jamais utilisées en prédiction.

Rapporter MAE globale et par pli, corrélations des résidus, signes opposés, segments catégories rares (modèle présent moins de 10 fois dans le train externe), anciens (année ≤ 2011), km absent, vendeur. Bootstrap apparié par vendeur 5 000 tirages graine 320320, correction Bonferroni sur tous les contrastes contre S9. Sélection si gain ≥ 0,03, 4/5 plis favorables et borne corrigée positive. Plis déjà explorés, donc résultats exploratoires. Budget total maximal 1 500 s, pilote compris, avec arrêt si coût projeté excessif. Pas de soumission, opération Git ou P33.
