# P9 — validation OOF complète de lambda 2

## Décision

Les plis 3, 4 et 5 de la graine **947123** ont été ajoutés en réutilisant les prédictions déjà calculées des plis 1 et 2. Seules les variantes **lambda 1** (référence) et **lambda 2** (candidat) ont été complétées. Aucun réglage de lambda ou des modèles n’a été effectué.

Sur les 5 000 prédictions OOF, lambda 2 n’améliore pas la référence :

| Modèle | MAE OOF 5 plis | Gain lambda 2 − référence |
|---|---:|---:|
| λ=1 | **3,18937** | — |
| λ=2 | 3,19233 | **−0,00296** |

Le gain est défini comme `perte absolue λ=1 − perte absolue λ=2`; un gain positif favorise lambda 2. Son intervalle bootstrap à 95 % groupé par vendeur est **[−0,03529 ; +0,03097]**. Il contient zéro et ne montre pas d’amélioration généralisable.

## Stabilité entre plis

| Pli | MAE λ=1 | MAE λ=2 | Gain λ=2 |
|---:|---:|---:|---:|
| 1 | 3,30814 | 3,24288 | +0,06526 |
| 2 | 3,15451 | 3,17297 | −0,01846 |
| 3 | 3,12632 | 3,13622 | −0,00990 |
| 4 | 3,19561 | 3,22152 | −0,02590 |
| 5 | 3,16224 | 3,18807 | −0,02582 |

Lambda 2 gagne sur **un pli sur cinq**. Le gain initial du pli 1 est annulé par les quatre autres plis, dont trois ajoutés ici. Cela montre pourquoi le résultat de présélection à deux plis ne suffisait pas pour conclure.

## Sous-groupes prédéfinis

L’intervalle est un bootstrap apparié à 10 000 tirages par grappes de vendeur, stratifié par type de vendeur. Les observations d’un même vendeur restent ensemble; les pertes λ=1 et λ=2 sont toujours rééchantillonnées par paires.

| Segment | n | Gain moyen | IC bootstrap 95 % | Plis avec gain positif |
|---|---:|---:|---:|---:|
| Toutes les annonces | 5 000 | −0,00296 | [−0,03529 ; +0,03097] | 1/5 |
| Négociables | 3 794 | −0,00391 | [−0,04683 ; +0,03938] | 1/5 |
| Négociables, professionnels | 1 435 | −0,02913 | [−0,10610 ; +0,05175] | 2/5 |
| Négociables, particuliers | 2 359 | +0,01144 | [−0,03816 ; +0,06139] | 2/5 |
| Kilométrage manquant, toutes annonces | 816 | −0,02580 | [−0,12983 ; +0,07801] | 2/5 |
| Négociables, kilométrage manquant | 634 | −0,03320 | [−0,16692 ; +0,09696] | 3/5 |
| Négociables, kilométrage observé | 3 160 | +0,00197 | [−0,03861 ; +0,04438] | 2/5 |

L’amélioration des annonces négociables sans kilométrage observée dans les deux premiers plis ne se maintient pas dans la suite : gains par pli **+0,0870, +0,0456, −0,2137, +0,0418, −0,1391**. Le résultat du segment est négatif en moyenne et très incertain. Chez les professionnels négociables, les gains sont **+0,0833, +0,0188, −0,1336, −0,0822, −0,0343** : seuls les deux premiers plis sont favorables.

Ces intervalles sont larges, surtout pour les sous-groupes. Ils ne prouvent pas que lambda 2 soit moins bon dans toute population; ils indiquent qu’aucun gain positif n’est établi ici. Le bootstrap respecte les vendeurs récurrents, mais ne représente pas toute l’incertitude liée au réentraînement ou à un changement de distribution.

## Calibration de la médiane

Pour une médiane prédite et une cible avec des valeurs répétées, on rapporte `P(y < ŷ)` et `P(y ≤ ŷ)`. L’intervalle entre ces deux parts reflète les égalités. La moyenne du résidu n’est pas utilisée pour décider d’une correction.

| Segment | λ | `P(y < ŷ)` | `P(y ≤ ŷ)` | Médiane de `y − ŷ` |
|---|---:|---:|---:|---:|
| Toutes | 1 | 0,353 | 0,588 | 0,000 |
| Toutes | 2 | 0,363 | 0,598 | 0,000 |
| Négociables | 1 | 0,465 | 0,507 | 0,000 |
| Négociables | 2 | 0,479 | 0,520 | 0,000 |
| Négociables, professionnels | 1 | 0,435 | 0,539 | 0,000 |
| Négociables, professionnels | 2 | 0,464 | 0,569 | 0,000 |
| Négociables, kilométrage manquant | 1 | 0,503 | 0,521 | −0,039 |
| Négociables, kilométrage manquant | 2 | 0,503 | 0,521 | −0,028 |

Les deux modèles ont une médiane OOF nulle du résidu sur l’ensemble et sur les principaux segments; pour les annonces sans kilométrage, elle reste légèrement négative dans les deux cas. La calibration ne suggère pas un avantage général de lambda 2.

## Protocole et intégrité

- Les plis 1 et 2 proviennent des sorties déjà produites lors de l’écran; seuls les plis 3 à 5 ont été entraînés dans cette étape. Les mêmes indices externes servent à λ=1 et λ=2.
- Les estimations Ridge sont hors pli dans les variables de base et dans chaque pli interne du correcteur. Les paramètres HGB/correcteur et la configuration Ridge restent ceux de `decote_net`.
- Les plis **8173 et 9029** n’ont pas été consultés. Aucune analyse du test, donnée externe, variable `n_messages` ou modèle préentraîné n’a été utilisée.
- Temps mesuré pour les trois plis restants : environ **273 secondes**. Aucun poids d’ensemble ni lambda n’a été réglé.
- Empreintes du modèle et du CSV de la cinquième soumission inchangées selon le manifeste officiel. Aucun fichier de cette soumission n’a été modifié.
- Aucune soumission Kaggle, aucun commit ni push.

## Conclusion

La piste lambda 2 n’est pas retenue : son OOF complet est légèrement moins bon que lambda 1, son intervalle bootstrap contient zéro et ses gains par sous-groupe ne résistent pas aux cinq plis. Conserver lambda 1 comme référence et le modèle de la cinquième soumission. Ne pas lancer de confirmation sur 8173/9029 pour cette variante.

Résultats détaillés dans `full_oof_summary.json`, `full_oof_fold_scores.csv`, `full_oof_segment_by_fold.csv` et `paired_gain_seller_bootstrap.csv`. La complétion reproductible des plis est documentée dans `complete_oof.py`; le calcul des métriques est dans `summarize_full_oof.py`.
