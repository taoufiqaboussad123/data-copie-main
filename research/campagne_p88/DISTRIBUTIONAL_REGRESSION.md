# P88 — Régression distributionnelle et ordinale

## Précédents confirmés dans les archives

- **P14** : probabilité de masse à 0 et à 0,3, puis queue logistique tronquée. Le modèle à poids conditionnels obtient 3,67830 contre 3,18491 sur deux plis; piste rejetée pour cette formulation.
- **P22** : P(Y=0|X), P(Y≤0,3|Y>0,X) puis neuf régressions quantiles LightGBM de la queue; les quantiles sont triés par observation avant reconstruction de la CDF. P22 partagé seul vaut 3,18180 contre S8 3,12259; mélange 50/50 3,10272, gain 0,01987, 2/5 plis et IC simultané [-0,01406; +0,05381].
- **P83-ter/quater** : reprend les composantes P22 et PIT local, avec T4=50 % S11 + 50 % T3. Cette combinaison est le meilleur candidat historique avec deux seeds P83-quater à 2,94481 et 2,95445.

Ces archives ont déjà séparé les atomes, reconstruit des CDF et extrait des médianes; une approche distributionnelle ne serait nouvelle que par le partage des seuils, sa calibration ou une validation nettement plus stricte.

## P88 : CDF logistique ordinale à seuils partagés

Le pilote ajuste une régression logistique L2 unique sur des lignes `(X, seuil)` avec cible `1[y≤seuil]`. Les coefficients des features sont communs à tous les seuils; chaque seuil dispose d’un intercept appris. Les catégories sont one-hot encodées, les transformations ajustées à l’intérieur de chaque pli. Les seuils sont monotones après projection par maximum cumulatif. Les seuils d’atomes 0 et 0,3 sont conservés et la médiane est inversée depuis la CDF.

Paramètres fixés avant l’évaluation dans `ordinal_pilot_config.json`; une seed P83, cinq plis externes, aucun réglage après lecture. Les prédictions OOF sont dans `ordinal_shared_cdf_oof.npz`; code dans `ordinal_shared_cdf.py`; protocole dans `PILOT_ORDINAL_PROTOCOL.md`.

### Résultats

| Modèle | MAE regroupée | Gain vs T4 | IC 95 % vendeur | Plis gagnés |
|---|---:|---:|---|---:|
| T4 | **2,94481** | — | — | — |
| Logit ordinal partagé | 3,82677 | -0,88196 | [-0,99513 ; -0,77696] | 0/5 |

Les cinq plis perdent de 0,714 à 1,153 points face à T4. La CDF est monotone par construction, mais sous-estime les probabilités cumulées dans les seuils centraux : F(0) moyenne 0,343 contre 0,357 observée; F(0,3) 0,447 contre 0,466; F(2) 0,497 contre 0,517. La médiane prédite est 2,80 en médiane contre une médiane cible à 1,5. Le Brier moyen est 0,13681 et le CRPS de grille 2,77180. La régularité cumulative et le partage linéaire des coefficients sous-ajustent la forme conditionnelle de la médiane.

**Décision : rejeter cette formulation; ne pas retuner sur ces plis.** Les résultats négatifs sont trop grands et stables pour justifier une autre seed exploratoire après coup. Une future approche pourrait apprendre des effets non linéaires partagés, mais elle nécessiterait une validation préenregistrée et une hypothèse distincte; aucune n’est retenue actuellement.
