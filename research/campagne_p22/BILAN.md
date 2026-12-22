# P22 · modèle séquentiel de négociation

## Décision

Conserver S8. Sur les cinq plis de développement 220319, le mélange 50/50 obtient 3,10272 contre 3,12259 pour S8. Le gain de 0,01987 reste sous 0,03, ne gagne que deux plis et son intervalle simultané contient zéro. Aucun candidat ne satisfait les critères préenregistrés. Aucun envoi, commit ou push.

## Distribution et méthode

Le train contient 1 787 zéros et 542 valeurs à 0,3 %. Aucune remise n’est strictement comprise entre 0 et 0,3 %. Le support de la concession minimale se réduit donc à 0,3 % dans les cinq apprentissages. `seller_type` contient 2 043 `dealer` et 2 957 `private`. L’ancienne comparaison à `professional` dans `research_features.py` produit des interactions nulles. Elle reste inchangée dans S8. P22 utilise explicitement `dealer` et `private`.

Les deux probabilités apprises sont `p0=P(Y=0|X)` et `pm=P(Y<=0,3|Y>0,X)`. La masse à 0,3 vaut `(1-p0)*pm`. Les neuf quantiles de la queue sont triés par observation et interpolés. La médiane est obtenue en inversant la distribution complète à 0,5. Pour la variante fixe, les prix fermes reçoivent zéro. La variante partagée apprend aussi sur les prix fermes. Le mélange utilise S8 et la variante partagée à poids égaux.

Les auxiliaires A/B et de marché sont reconstruits dans chaque apprentissage externe. S8 est reproduit sur son premier pli historique avec un écart maximal nul. Aucune calibration n’est ajustée sur les plis externes. Le calcul a pris 871,5 secondes, contrôle de parité compris, sous le plafond de 40 minutes.

## Résultats appariés

| Configuration | MAE | Gain contre S8 | IC simultané 95 % | Plis gagnés |
|---|---:|---:|---|---:|
| S8 | 3,12259 | — | — | — |
| P22 zéro imposé | 3,19565 | −0,07306 | [−0,13433 ; −0,01179] | 0/5 |
| P22 partagé | 3,18180 | −0,05921 | [−0,12717 ; +0,00875] | 2/5 |
| S8/P22 partagé 50/50 | 3,10272 | +0,01987 | [−0,01406 ; +0,05381] | 2/5 |

| Pli | S8 | Fixe | Partagé | Mélange |
|---|---:|---:|---:|---:|
| 1 | 3,34052 | 3,34517 | 3,29068 | 3,25768 |
| 2 | 3,09946 | 3,20691 | 3,21813 | 3,11952 |
| 3 | 3,04517 | 3,09495 | 3,03960 | 2,99715 |
| 4 | 2,94798 | 3,04565 | 3,06529 | 2,95863 |
| 5 | 3,17984 | 3,28557 | 3,29530 | 3,18062 |

Les intervalles utilisent 5 000 tirages appariés par vendeur et corrigent les trois comparaisons contre S8. Ils conditionnent sur les prédictions OOF et ne couvrent pas toute l’incertitude de recherche. La nouvelle graine réutilise les mêmes observations historiques.

## Segments et calibration

| Segment | S8 | Fixe | Partagé | Mélange |
|---|---:|---:|---:|---:|
| Professionnels négociables | 3,3168 | 3,4270 | 3,4174 | 3,3112 |
| Particuliers négociables | 3,5732 | 3,6609 | 3,6462 | 3,5417 |
| Prix fermes | 2,0102 | 2,0102 | 1,9931 | 1,9959 |
| Photos 0–2 | 3,6747 | 3,7277 | 3,7109 | 3,6285 |
| Photos 3–5 | 3,1835 | 3,2826 | 3,2726 | 3,1811 |
| Photos 6–10 | 2,5362 | 2,6015 | 2,5865 | 2,5234 |
| Anciens négociables sans km | 6,5967 | 6,6189 | 6,6022 | 6,5208 |

Chez les négociables avec probabilité de zéro entre 0,4 et 0,6, la variante partagée prédit 0,500 en moyenne contre 0,476 observé sur 359 lignes. Pour la probabilité de concession minimale conditionnelle à une remise positive, la moyenne est 0,482 contre 0,579 sur 197 lignes proches de 0,5. La calibration de `P(Y<=0,3)` proche de 0,5 donne 0,492 contre 0,510 sur 565 lignes. Ces groupes descriptifs restent incertains.

La corrélation des résidus signés S8/partagé vaut 0,9211, avec 8,42 % de signes opposés. Le mélange exploite une certaine complémentarité. Le gain fluctue fortement selon le pli et ne justifie pas de promouvoir le modèle.

## Reproduction

[Protocole](PROTOCOLE.md) · [Script](run.py) · [Analyse](analyze.py) · [Résultats et calibration](results.json) · [Segments](segments.csv) · [Profil cible](target_profile.json) · [Exécution](run_info.json). Les cinq fichiers `fold_*.npz` contiennent les prédictions et probabilités hors pli. Les partitions 8173/9029 et les fichiers S8 restent préservés.
