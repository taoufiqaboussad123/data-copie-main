# P11 — Distribution postérieure du kilométrage manquant

Date : 14 décembre 2026  
Référence : `decote_net`, cible auxiliaire lambda = 1  
Développement : plis 1 et 2 du protocole P9/P10, graine `947123`  
Décision : **ne pas poursuivre à cinq plis; P11 ne remplace pas la référence**

## Hypothèse

Pour une annonce sans kilométrage, les caractéristiques du véhicule donnent une distribution initiale de kilométrages plausibles. Le prix affiché peut ensuite favoriser certains scénarios, mais cette vraisemblance doit rester prudente car le prix comprend une marge vendeur et du bruit. Les variables postérieures pourraient aider `decote_net` à traiter les annonces sans kilométrage.

## Modèle probabiliste testé

1. Dans chaque pli, une grille de 11 valeurs de `log1p(km)` est calculée aux quantiles 5 %, 14 %, …, 95 % des kilométrages observés du seul train de ce pli.
2. Un classifieur HistGradientBoosting estime les probabilités initiales des scénarios à partir des caractéristiques du véhicule (marque, modèle, année, motorisation, transmission, type de carrosserie, historique/état et informations vendeur). Il ne reçoit ni prix ni remise.
3. Un HistGradientBoosting distinct estime `log(prix affiché)` en fonction des mêmes covariables et d'un scénario de kilométrage. Il est entraîné uniquement sur les annonces dont le kilométrage est connu. Ses résidus hors pli donnent une dispersion robuste et un décalage par type de vendeur, pour refléter le bruit et la marge potentielle.
4. Pour chaque annonce sans kilométrage, la vraisemblance du prix affiché met à jour le prior. Les échelles de dispersion testées sont 0,75×, 1× et 1,5×.
5. Les sorties comprennent moyenne et dispersion du kilométrage, intervalle 10–90 %, entropie, prix affiché intégré sous la distribution, dispersion du prix intégré et écart au prix observé.

Le prix affiché est une observation disponible au moment de la prédiction, pas la cible de remise. `discount` n'est jamais transmis aux modèles de kilométrage ou de vraisemblance de prix. Les transformations, grilles, encodeurs et modèles sont ajustés à l'intérieur des plis concernés. Dans le correcteur imbriqué, le posterior est recalculé uniquement avec le sous-pli d'apprentissage. Les kilomètres masqués artificiellement ne servent ni à l'ajustement du prior ni à celui du modèle de prix.

L'architecture HGB de `decote_net` et son correcteur sont conservés. Deux variantes sont comparées : ajout du prior sans prix (`prior`) et ajout du posterior conditionné par le prix (`posterior`). La référence OOF rang 0 est réutilisée après contrôle de parité P9 exact.

## Reconstruction sur kilomètres connus masqués

Dans chaque train externe, 20 % des annonces à kilométrage connu sont masquées en tenant les vendeurs séparés. On infère leur kilométrage sans accès à la valeur cachée; 690 annonces sont évaluées au pli 1 et 646 au pli 2.

| Méthode | MAE de `log1p(km)` | Couverture de l'intervalle 10–90 % | Largeur moyenne de l'intervalle (km) | Log-score discret (plus bas = meilleur) |
|---|---:|---:|---:|---:|
| Prior sans prix | 0,7961 | 69,8 % | 60 092 | 1,8308 |
| Prix, échelle 0,75× | 0,8055 | 64,2 % | 48 942 | 2,0464 |
| Prix, échelle 1× | 0,8003 | 67,1 % | 51 969 | 1,9836 |
| Prix, échelle 1,5× | 0,8018 | 68,9 % | 55 227 | 1,8966 |

La condition sur le prix n'améliore pas l'erreur moyenne en log-kilométrage ni le log-score par rapport au prior. Elle resserre les intervalles, mais leur couverture reste nettement sous les 80 % visés : le posterior est trop concentré. Le réglage d'échelle ne donne pas une amélioration stable d'un pli à l'autre.

## Remises : validation OOF à deux plis

| Pli | Référence `decote_net` | Prior sans prix | Posterior avec prix |
|---:|---:|---:|---:|
| 1 | 3,30814 | 3,32235 | 3,31804 |
| 2 | 3,15451 | 3,26209 | 3,27816 |
| **2 000 lignes OOF** | **3,23132** | **3,29222** | **3,29810** |

Le posterior est moins bon de **0,06677 MAE** au total; le prior seul est moins bon de **0,06090**. Il n'y a donc pas de gain global qui approche le seuil de +0,03.

### Sous-groupes définis par kilométrage

| Segment | n | Référence | Prior | Posterior | Gain posterior vs référence |
|---|---:|---:|---:|---:|---:|
| Kilométrage manquant | 331 | 5,75280 | 5,86768 | 5,70059 | +0,05221 |
| Kilométrage observé | 1 669 | 2,73126 | 2,78145 | 2,82163 | −0,09037 |
| Négociable et kilométrage manquant | 259 | 6,31728 | 6,46410 | 6,25056 | +0,06672 |
| Concessionnaire et kilométrage manquant | 88 | 7,18795 | 7,62841 | 7,25156 | −0,06361 |
| Particulier et kilométrage manquant | 171 | 5,86922 | 5,86492 | 5,73543 | +0,13380 |

Pour les 331 kilomètres véritablement manquants des deux plis, le posterior améliore la MAE de remise de **0,05221** en moyenne. Mais l'effet est +0,240 au pli 1 et −0,113 au pli 2. L'IC bootstrap à 95 %, rééchantillonné par vendeur, est **[−0,195 ; +0,284]**. Ce gain est donc très incertain et non reproductible sur les deux plis. La forte dégradation sur les kilométrages observés explique aussi la perte globale.

## Annonces réellement sans kilométrage

Les 155 annonces manquantes du pli 1 ont une moyenne de kilométrage postérieur de 120 788 km, contre 110 857 km pour le prior. Pour les 176 du pli 2, ces valeurs sont 117 968 km et 110 369 km. Ce sont des résumés de distributions estimées, pas des kilométrages vérifiés : la valeur réelle est inconnue et aucune précision ne peut leur être attribuée directement.

L'écart moyen-type postérieur sur `log1p(km)` est d'environ 0,29–0,30; l'entropie normalisée moyenne est de 0,53–0,54. Le prix affiché intégré est d'environ 74 k€ au pli 1 et 83 k€ au pli 2, avec une dispersion intégrée moyenne de 7,2–8,5 k€. Cette variation reflète les véhicules différents des deux plis, pas un gain démontré de prédiction.

## Décision de poursuite

Le segment manquant est au cœur de l'hypothèse et son gain ponctuel de 0,052 est intéressant à noter. Toutefois, il change de signe entre les deux plis, son intervalle groupé par vendeur est très large, l'inférence du kilométrage ne s'améliore pas de manière convaincante quand le prix est utilisé, et la MAE globale se détériore. Le critère de poursuite sur segment n'est donc pas satisfait. **Je n'ai pas lancé les trois plis restants.**

La référence `decote_net` reste inchangée. Les résultats P11 sont conservés comme expérience négative; ils suggèrent que le prix affiché renseigne peu sur le kilométrage au-delà des caractéristiques déjà connues, et qu'une distribution trop concentrée risque de faire perdre de l'information.

## Ressources et intégrité

- Temps du dépistage complet à deux plis : environ **10 min 3 s**, dans le budget initial de 30 minutes.
- Données officielles du challenge uniquement; aucun enrichissement externe, modèle préentraîné ou dépendance installée.
- Plis réservés `8173` et `9029` non consultés.
- La cinquième soumission n'a été ni modifiée ni remplacée. Aucune soumission Kaggle, aucun commit ni push.

## Artefacts conservés

- `run_p11_screen.py` : inférence et validation imbriquées, masquage artificiel et variantes de sensibilité.
- `p11_twofold_summary.json` : résultats de remise, reconstruction, sensibilité et kilométrages réellement manquants.
- `p11_twofold_oof_predictions.npz` : prédictions OOF de référence, prior et posterior.
- `p11_masked_km_reconstruction.csv` : reconstruction hors échantillon sur les kilométrages masqués.
- `p11_true_missing_summaries.csv` : résumés descriptifs des distributions estimées pour les kilomètres réellement manquants.
