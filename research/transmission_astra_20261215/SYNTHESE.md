# Transmission scientifique à Astra

## État au 15 décembre 2026

S9 est la référence publique officielle communiquée par l’équipe. Score 3,01505, rang 9, neuvième soumission, référence Kaggle 59938629. S8 avait 3,04037. Le gain public est de 0,02532 point.

S9 utilise 50 % S8, 25 % P22 partagé et 25 % P25-bis sélectionné. Sur les cinq plis de développement 220319, P26 obtenait 3,09403 contre 3,12259 pour S8, gain 0,02856, cinq plis favorables et IC corrigé [0,00640 ; 0,05073]. Ce résultat est exploratoire. Au réentraînement complet, P25-bis a choisi alpha 1,5 et ses prédictions reproduisent S8 à 3,55e−15 près. La recette envoyée équivaut numériquement à 75 % S8 et 25 % P22 partagé. Cette équivalence est importante pour interpréter le gain public.

Le jeu de développement compte 5 000 annonces et le test 3 000. Les graines 8173 et 9029 restent réservées. Les plis 220319 ont servi à plusieurs choix et ne constituent plus une confirmation indépendante. Les scores obtenus sur des graines différentes ne sont pas directement comparables.

## Chronologie des expériences

Les liens pointent vers les rapports originaux. Les gains sont des points de MAE, positifs quand le candidat réduit l’erreur. Les écrans sur deux plis ne valent pas une validation sur cinq plis.

| Campagne | Hypothèse et résultat | Décision |
|---|---|---|
| [P0](../campagne_01/RAPPORT.md) | Reproduction des références, contrôle des corrections de résidus et validation hybride/vendeur. | Séparer les auxiliaires dans les sous-plis. |
| [P1](../campagne_01/RAPPORT.md) | Normalisation des unités de prix et de cylindrée, gain de 0,05454 sur l’ancien HGB hybride pour les deux corrections. | Conserver les unités corrigées et les indicateurs. |
| [P2](../campagne_01/RAPPORT.md) | Prix net comme auxiliaire et écart de prix en variable. La conversion directe du prix net donne 10,42587 en hybride. `decote_net` atteint 3,18923 en moyenne historique. | Sélectionner pour confirmation. |
| [P3](../confirmation_p3/BILAN.md) | Confirmation de `decote_net` à 3,20607 contre 3,29366 sur 731 et 1907. | Référence de la cinquième soumission, 3,07324 public. |
| [P4](../campagne_p4/BILAN.md) | Kilométrages latents et segmentations. Gain du premier essai 0,00166 sur deux plis. | Pas de progrès stable. |
| [P5](../campagne_p5_exploration/BILAN.md) | Analyse des résidus. Les grandes remises concentrent les erreurs élevées. | Diagnostic descriptif, sans nouvel entraînement. |
| [P6](../campagne_p6/BILAN.md) | Dispersion par vendeur et correcteur conditionnel perdent 0,09210 et 0,00839. | Rejeter les variantes. |
| [P7](../campagne_p7/BILAN.md) | Densité de comparables, médiane locale et géographie. Meilleur gain 0,01704, instable sur deux plis. | Arrêter les pistes testées. |
| [P8](../campagne_p8/BILAN.md) | QRF et rapport semi-paramétrique atteignent 3,55640 et 3,75731 contre 3,07433 sur deux plis. | Conserver la référence. |
| [P9](../campagne_p9/BILAN_COMPLET.md) | Cible log avec lambda 2, 3,19233 contre 3,18937 pour lambda 1. | Conserver lambda 1. |
| [P10](../campagne_p10/BILAN.md) | Factorisation rang 2 des valorisations par modèle et année. | Gain insuffisant seul, conserver pour le mélange P12. |
| [P11](../campagne_p11/BILAN.md) | Inférence bayésienne du kilométrage à partir du prix, deux plis. | Pas de gain robuste. |
| [P12](../campagne_p12/BILAN.md) | Mélange 50/50 S5/S6 à 3,15903 sur 947123. | Référence locale historique. |
| [P13](../campagne_p13/CLOTURE.md) | Valeur latente co-apprise. Non-convergence initiale résolue dans P13-bis en 438 itérations. | Performance insuffisante au premier pli. |
| [P14](../campagne_p14/BILAN.md) | Distributions à un ou deux régimes avec atomes 0 et 0,3 %. | Perte sur les deux plis, pas de poursuite. |
| [P15](../campagne_p15/BILAN.md) | Politique de correction avec abstention. Couverture 0 %, gain nul. | Écran rapide, pas de confirmation imbriquée. |
| [P16](../campagne_p16/resume.json) | Audit descriptif des erreurs et de l’historique d’entretien, du kilométrage et des paires. | Hypothèses pour P17–P19, sans preuve causale. |
| [P17](../campagne_p17/BILAN.md) | Retirer l’entretien des auxiliaires dégrade les deux branches. | Conserver l’entretien. |
| [P18](../campagne_p18/BILAN.md) | Différences de remises entre véhicules appariés. Ridge par paires moins bonne que P12. | Mélange presque neutre, aucun gain robuste. |
| [P19](../campagne_p19/BILAN.md) | Décote d’affichage liée à l’absence de km, ajustement hiérarchique sans imputation. | B et C n’améliorent pas P12. |
| [P20-A](../campagne_p20/BILAN_P20_A.md) | Séparation A/B, 3,18135, gain 0,02190 sur 170319. | Sous le seuil 0,03. |
| [P20-B](../campagne_p20/BILAN_P20_B.md) | Retrait du correcteur coûte 0,03744. Diversifier seulement ses partitions perd 0,00122. | Conserver le correcteur. |
| [P20-C](../campagne_p20/BILAN_P20_C.md) | Noyau quantile Nyström à 3,49269 contre P12 3,19155. | Rejeter. |
| [P20-D](../campagne_p20/BILAN_P20_D.md) | Diversification complète des partitions S5, mélange à 3,17432 contre 3,19155. | Candidate non confirmée. |
| [P21](../campagne_p21/BILAN_P21_A_PHASE1.md) | Mélange P20-A/P20-D à 3,15345 contre 3,19155. | Devient la recette S8, score public 3,04037. |
| [P22](../campagne_p22/BILAN.md) | Modèle séquentiel des masses 0 et 0,3 % puis quantiles. Mélange avec S8 à 3,10272 contre 3,12259. | Branche partagée retenue dans S9. |
| [P23](../campagne_p23/BILAN.md) | Valorisation hiérarchique et incertitude. Mélange 3,12746 contre 3,12259. | Rejeter les variantes. |
| [P24](../campagne_p24/BILAN.md) | Boosting L1/lissé, encodage régularisé. Mélange prioritaire 3,15081. | Rejeter. |
| [P25](../campagne_p25/BILAN.md) | Capacité HGB et fréquence des catégories. Mélange 3,11627, gain 0,00632. | Candidate secondaire non confirmée. |
| [P25-bis](../campagne_p25bis/BILAN.md) | Alpha Ridge sélectionné en interne, 3,11304, gain 0,00955. | Candidate secondaire non confirmée. |
| [P26](../campagne_p26/BILAN.md) | Mélanges fixes des OOF, meilleur 3,09403, gain 0,02856 sur 220319. | S9 soumise, score public 3,01505. |

## Références publiques

| Soumission | Score public | Archive |
|---|---:|---|
| S5 | 3,07324 | [Manifeste](../../models/references/kaggle_submission5_decote_net_20261214/reference_manifest.json) |
| S7 | 3,05734 | [Manifeste](../submission7/manifest.json) |
| S8 | 3,04037 | [Manifeste](../submission8/manifest.json) |
| S9 | 3,01505 | [Manifeste](../submission9/manifest.json) · [Résultat](../submission9/kaggle_result.json) |

Les scores sont publics et portent sur une partie du test. Aucun score privé n’est connu. Le rang communiqué pour S9 est le 9e.

## Limites à conserver dans les conclusions

- Les auxiliaires de prix net utilisent une cible dérivée de la remise uniquement dans l’apprentissage. Le prix intrinsèque du véhicule reste inobservable.
- La recherche répétée sur 220319 introduit un risque de sélection. Les intervalles bootstrap par vendeur conditionnent sur les OOF et ne couvrent pas toute l’incertitude de réentraînement.
- P25 et P25-bis ont utilisé des substituts internes pour limiter le calcul. P25-bis n’a pas de comparaison externe complète pour chaque alpha fixe.
- S9 complet a sélectionné alpha 1,5. L’effet public ne prouve donc pas que la diversité de P25-bis mesurée sur certains plis se généralise.
- Les anciennes interactions utilisant `professional` sont nulles car les catégories réelles sont `dealer` et `private`. P22 utilise les catégories correctes. Les recettes historiques restent inchangées.
