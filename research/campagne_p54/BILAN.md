# P54 · Distribution locale des concessions

## Décision

Conserver S11, référence publique à **2,90427**. P54 obtient **3,01161** en MAE de développement contre **2,99084** pour S11. La perte de 0,02077 point ne justifie aucune promotion. P53 est [clôturée](../campagne_p53/CLOTURE.md). Aucune archive P52 n’a été identifiée.

## Protocole et séparation

Le [protocole](PROTOCOLE.md) fixe les règles avant calcul. Les cinq plis 220319 et les prédictions S11 archivées sont alignés par identifiant. Pour une annonce négociable, les références proviennent exclusivement du train externe, de la même ville et d’autres vendeurs. Le voisinage reprend les vingt plus proches au maximum à moins de 0,04°. Aucun ajustement de modèle ni de coefficient n’est nécessaire. Les fréquences et quantiles ne consultent jamais la cible de la requête. La reconstruction de la correction S11 concorde à 3,6 × 10⁻¹⁵ près.

S11 utilise une moyenne géographique pour corriger S9. P53 utilisait des résidus internes. P54 estime plutôt une distribution empirique de remises, régularisée vers la ville, puis transporte le rang de la prédiction S11 dans cette distribution. Cette dernière étape est une approximation fixe qui peut doubler une partie de l’information géographique déjà présente dans S11.

## Résultats de prédiction

| Population | n | S11 | P54 | Gain |
|---|---:|---:|---:|---:|
| Toutes | 5 000 | 2,99084 | 3,01161 | −0,02077 |
| Négociables | 3 794 | 3,30482 | 3,33220 | −0,02737 |
| Anciens négociables sans km | 492 | 6,35596 | 6,24679 | +0,10916 |
| Professionnels | 2 043 | 2,48099 | 2,53846 | −0,05748 |
| Particuliers | 2 957 | 3,34310 | 3,33851 | +0,00459 |
| Km absent | 816 | 5,51447 | 5,44835 | +0,06612 |

Les gains globaux par pli sont −0,07576, +0,02587, −0,04129, +0,01841 et −0,03108. L’intervalle bootstrap apparié par vendeur à 95 % vaut [−0,05173 ; +0,01167]. Le segment ancien négociable sans km gagne sur quatre plis sur cinq, mais son intervalle [−0,03607 ; +0,26143] couvre zéro. Le gain sur les 816 annonces sans km reste également incertain. Aucune règle spécifique à ces segments n’a été sélectionnée.

## Distribution et calibration

Sur 3 794 négociables, le taux observé de remise nulle est 20,35 %, celui de remise ≤0,3 % est 34,37 % et celui de remise ≥15 % est 11,99 %. Les probabilités moyennes locales sont respectivement 20,24 %, 34,36 % et 12,29 %. Des moyennes proches peuvent masquer des erreurs individuelles.

| Événement | Brier ville | Brier local régularisé |
|---|---:|---:|
| Nul | 0,16314 | 0,16659 |
| ≤0,3 % | 0,22087 | 0,20899 |
| ≥15 % | 0,10444 | 0,10204 |

Un Brier plus faible est meilleur. Ces scores comparent deux distributions empiriques, pas des probabilités issues de S11. Les pertes quantiles locales aux niveaux 0,1 / 0,25 / 0,5 / 0,75 / 0,9 sont 0,628 / 1,549 / 2,456 / 2,318 / 1,465, contre 0,626 / 1,555 / 2,615 / 2,451 / 1,523 pour la ville. La médiane locale seule donne une MAE de 4,91210 sur les négociables, contre 5,23097 pour la médiane de ville et 3,30482 pour S11. La distribution locale contient donc un signal relatif à la ville, mais sa règle de transport dégrade S11.

Le détail des fréquences par classe de probabilité et des quantiles est dans [distribution_detail.json](distribution_detail.json). Les intervalles de MAE utilisent 5 000 tirages par vendeur, sans correction de multiplicité. Ils conditionnent sur les prédictions et les plis de développement déjà utilisés. Les constats par segment restent exploratoires.

## Reproduction et coût

Exécuter `python -B -m research.campagne_p54.run`, puis `python -B -m research.campagne_p54.diagnostic_distribution` depuis la racine. Le premier pli a pris environ 1,5 s et le calcul principal 9,1 s, sous le budget de 600 s. Aucun entraînement n’a été nécessaire. [Résultats](results.json) · [Prédictions et distributions OOF](oof_aligned.npz) · [Code](run.py).

Les données sont exclusivement officielles, sans `n_messages`. Les partitions 8173 et 9029 et S11 sont préservés. Aucune soumission Kaggle ni opération Git.
