# P12 · Mélanges S5/S6 sur les cinq plis communs

**Décision du 14 décembre 2026.** Retenir le 50/50 comme témoin de développement. Sa MAE hors pli est de **3,15903**. Le gain contre S6 est de 0,01966, inférieur au seuil pratique de 0,03 utilisé en P10. Aucun poids n’a été choisi sur Kaggle. Aucune soumission préparée.

## Comparaison appariée

Poids dans l’ordre S5 puis S6. Un gain positif indique une baisse de MAE. Les intervalles à 95 % sont calculés sur les différences de pertes, à poids fixes.

| Poids | MAE | Gain contre S5 [IC] | Gain contre S6 [IC] |
|---|---:|---:|---:|
| 100/0 | 3,18937 | 0 | −0,01067 [−0,03920 à 0,01785] |
| 75/25 | 3,16802 | 0,02134 [0,01379 à 0,02898] | 0,01067 [−0,01148 à 0,03303] |
| **50/50** | **3,15903** | **0,03033 [0,01561 à 0,04528]** | **0,01966 [0,00442 à 0,03530]** |
| 25/75 | 3,16260 | 0,02676 [0,00526 à 0,04869] | 0,01609 [0,00839 à 0,02413] |
| 0/100 | 3,17869 | 0,01067 [−0,01785 à 0,03920] | 0 |

| Pli | S5 | 75/25 | 50/50 | 25/75 | S6 |
|---|---:|---:|---:|---:|---:|
| 1 | 3,30814 | 3,26897 | 3,24467 | 3,23200 | 3,23378 |
| 2 | 3,15451 | 3,13480 | 3,12514 | 3,12511 | 3,13755 |
| 3 | 3,12632 | 3,10258 | 3,09546 | 3,09971 | 3,11598 |
| 4 | 3,19561 | 3,18542 | 3,18197 | 3,19084 | 3,21003 |
| 5 | 3,16224 | 3,14833 | 3,14793 | 3,16536 | 3,19610 |

Le 50/50 gagne cinq plis face à S5 et quatre face à S6. Au pli 1, il perd 0,01088 contre S6. Il reste premier après exclusion descriptive des cinq plus gros vendeurs, avec 3,26113 contre 3,29166 pour S5 et 3,26449 pour 25/75. Voir [sensibilité](sensibilite.csv).

## Ce que le mélange corrige

Sur les 5 000 lignes, les corrélations de Pearson sont de 0,97359 entre prédictions, 0,97698 entre résidus signés et 0,97101 entre pertes absolues. Hors prix fermes, les deux dernières restent à 0,9682 et 0,9509. L’écart absolu moyen entre prédictions est de 0,68978 point, ou 0,9090 sur les négociables.

Pour les résidus u et v, le gain du 50/50 face à la moyenne des deux pertes vaut exactement **min(|u|, |v|)** si uv < 0, zéro sinon. Seules 307 lignes ont des erreurs de signes opposés, 3 468 ont des erreurs strictement de même signe et 1 225 au moins une prédiction exacte. L’effet de cette complémentarité vaut 0,02499 point sur la MAE globale. Le choix du meilleur modèle par ligne avec connaissance de la cible donnerait 2,86413. La projection de chaque cible sur l’intervalle entre les deux prédictions donnerait 2,83914. Cette seconde valeur est une borne inférieure pour tout mélange convexe de ces prédictions sur cet échantillon. Elle ne prédit pas le résultat privé.

| Segment | n | MAE 50/50 | Gain S5 | Gain S6 [IC 95 %] |
|---|---:|---:|---:|---:|
| Fermes | 1 206 | 2,01020 | 0 | 0 |
| Négociables | 3 794 | 3,52421 | 0,03997 | 0,02590 [0,00580 à 0,04579] |
| Négociables professionnels | 1 435 | 3,32357 | 0,05032 | 0,01019 [−0,02352 à 0,04400] |
| Négociables particuliers | 2 359 | 3,64627 | 0,03368 | 0,03546 [0,01039 à 0,06078] |
| Négociables avec km | 3 160 | 2,99417 | 0,04316 | 0,02307 [0,00219 à 0,04436] |
| Négociables sans km | 634 | 6,16606 | 0,02409 | 0,04005 [−0,01664 à 0,10011] |
| Anciens négociables sans km | 492 | 6,63539 | 0,01450 | 0,05577 [−0,01057 à 0,12228] |
| Remise réelle ≥ 15 % | 517 | 10,45024 | 0,04438 | 0,02480 [−0,03846 à 0,09150] |

Le dernier segment est descriptif, inaccessible à l’inférence. Voir les trois mélanges dans [scores](scores.csv), les [plis par segment](plis.csv) et la [complémentarité](complementarite.csv). Les cellules marque–modèle–année sont comptées dans le seul apprentissage externe. Les segments se recouvrent. L’année limite des anciens est 2011 incluse.

## Robustesse et limites

- **Alignement.** Les index couvrent chacun exactement 0 à 4 999. Chaque numéro de pli correspond au KFold mélangé 947123. S5 vient de lambda1 de P9 dont la parité exacte est archivée par P10. S6 vient de rank2 de P10. Les moyennes des deux références concordent à 1e−10 près. Les empreintes avant et après figurent dans [audit.json](audit.json). Les CSV soumis ont uniquement été hachés.
- **Poids.** À tour de rôle, choisir sur quatre plis puis appliquer au cinquième. Le 50/50 est choisi cinq fois parmi les trois mélanges, y compris si S5 et S6 purs sont admissibles. En continu, la MAE est minimisée par la médiane des ratios (y−S6)/(S5−S6), pondérée par |S5−S6| et bornée à [0,1]. Les lignes où les prédictions coïncident ne pèsent pas. Les poids S5 varient de 36,93 % à 54,27 % avec une MAE croisée de 3,16119. L’optimum rétrospectif unique calculé sur tout l’échantillon est à 49,69 % pour 3,159032, sans intérêt pratique. [Poids détaillés](validation_poids.csv).
- **Précision.** Bootstrap apparié, 5 000 tirages avec remise de vendeurs entiers, 3 086 vendeurs au total. Le 50/50 est premier dans 81,08 % des tirages sur la grille complète. Les IC percentiles restent conditionnels aux prédictions et aux poids. Pour les six gains planifiés, une bande simultanée approximative obtenue par le maximum des écarts bootstrap centrés donne une marge commune de 0,02315. Le gain du 50/50 contre S6 devient [−0,00350 à 0,04281]. Les intervalles par segment sont exploratoires.
- **Dépendance.** Le pli évalué est exclu du choix direct des poids, mais ses cibles ont pu servir à entraîner les modèles produisant les quatre autres plis OOF. Les vendeurs traversent aussi les plis. Ce contrôle de sensibilité ne remplace pas une validation imbriquée. Les intervalles CV figent les poids déjà choisis. La graine 947123 a servi aux campagnes P9 à P11. Les partitions 8173 et 9029 restent réservées. Aucun résultat de développement n’est une projection Kaggle.

## Reproduction locale

Depuis la racine, exécuter les deux scripts avec le Python du projet. Ils ne lancent aucun ajustement de prédicteur et régénèrent uniquement les tableaux P12.

```powershell
.\.venv-windows\Scripts\python.exe -B research/campagne_p12/blending.py
.\.venv-windows\Scripts\python.exe -B research/campagne_p12/diagnostic.py
```

Voir [le diagnostic et le plan proposé](PLAN.md) et [les descriptifs de la queue](queue.csv).
