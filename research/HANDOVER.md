# NHXDS — Relais scientifique · 16 décembre 2026

## P61–P63 · état actuel

[P61 clôturée](campagne_p61/CLOTURE.md) · [P62](campagne_p62/BILAN.md) abandonne les frontières économiques locales après un contraste non stable. [P63-A](campagne_p63_a/BILAN.md) termine le pilote CPU à 4,08366 contre 3,20976 pour S11 sur le même pli. Aucune validation complète lancée. Le téléchargement CUDA reste suspendu avec ses fragments conservés. S11 reste la référence publique à 2,90427 et locale à 2,99084. Les partitions 8173 et 9029 restent réservées. Aucun envoi ni opération Git.

## P38 · Modèles directs clôturés, S9 conservé

[Bilan](campagne_p38/BILAN.md) · [Synthèse](campagne_p38/SYNTHESE.md) · [Résultats](campagne_p38/results.json) · [OOF](campagne_p38/oof_aligned.npz) · [Clôture P37](campagne_p37_simplicite/CLOTURE.md).

Sur les cinq plis 220319, le prix relatif améliore chaque famille et représentation sur 5/5 plis. CatBoost complet avec Z obtient 3,49061, contre 3,09992 pour S9. Les gains de représentation complète restent incertains après correction. S9 reste la référence officielle à 3,01505 sur Kaggle. Aucun envoi ni opération Git. Les partitions 8173 et 9029 restent réservées. Attendre l'autorisation avant toute nouvelle campagne.

## P37 · SVR directs clôturés, S9 conservé

[Bilan](campagne_p37_simplicite/BILAN.md) · [Synthèse](campagne_p37_simplicite/SYNTHESE.md) · [Résultats](campagne_p37_simplicite/results.json) · [OOF](campagne_p37_simplicite/oof_aligned.npz).

Sur les plis 220319, A obtient 3,65401, B avec prix relatif 3,61496 et C gaussien 3,48912. Le prix relatif et le noyau améliorent leurs témoins sur 5/5 plis, mais S9 reste à 3,09992. Les 195 ajustements ont convergé en 59,37 s au total, pilote compris. Aucun candidat ne remplace S9, référence Kaggle à 3,01505. Les partitions 8173 et 9029 restent réservées. Aucun envoi ni opération Git. Attendre l'autorisation avant toute nouvelle expérience.

## P36 · H1 clôturée, S9 conservé

[Bilan](campagne_p36/BILAN.md) · [Synthèse](campagne_p36/SYNTHESE.md) · [Résultats](campagne_p36/results.json) · [OOF](campagne_p36/oof_aligned.npz) · [Courbes](campagne_p36/curves.svg) · [Corrections](campagne_p36/CORRECTIONS.md).

Sur les cinq plis 220319, le mélange à courbes partagées obtient 3,20188 contre 3,09992 pour S9, avec 0/5 pli favorable. Les interactions de km absent améliorent l'ablation sans ces interactions, mais le modèle reste moins précis que S9, y compris sur les 492 anciens négociables sans km. Un premier passage invalide sur tous les prix est archivé séparément. Le passage corrigé respecte la segmentation du plan.

S9 reste la référence officielle à 3,01505 sur Kaggle, 75 % S8 et 25 % P22 partagé. Aucun H2, aucun envoi ni opération Git. Les partitions 8173 et 9029 restent réservées. Attendre l'autorisation avant toute nouvelle expérience.

## P35 · Audit fondamental Astra terminé, entraînement en attente d'autorisation

S9 reste la référence, 3,01505 public et 3,09992 OOF sur 220319, 75 % S8 et 25 % P22 partagé. [Rapport](campagne_p35_audit_fondamental_astra/RAPPORT.md) · [Synthèse](campagne_p35_audit_fondamental_astra/SYNTHESE.md) · [Plan](campagne_p35_audit_fondamental_astra/PLAN.md) · [Diagnostic](campagne_p35_audit_fondamental_astra/DIAGNOSTIC.json) · [Script](campagne_p35_audit_fondamental_astra/audit.py).

Gain OOF plafonné à environ 0,01311 pour tout mélange convexe global de S8, P22 partagé, P29 masse et tronqué, P32 CatBoost natif. En ajoutant les cinq variantes finales P34, plafond de 0,01867. P34 vérifiée sur cinq plis, meilleure variante technique à 3,09410, gain 0,00582 sur 3/5 plis. Aucun gain vers 2,70 démontré. Priorité proposée H1, médiane à courbes de prix partagées avec interactions du kilométrage absent. H2, apprentissage de seuils avec partage partiel.

P35 a seulement analysé les données et sorties existantes. Aucun entraînement, aucune soumission, aucune utilisation de 8173 ou 9029. Dictionnaire et règlement exhaustifs indisponibles localement. Attendre l'autorisation avant toute expérience.

## P33 · diagnostic descriptif, autorisation d’entraînement en attente

P32 est clôturée sans promotion. S9 reste la référence officielle à **3,01505** sur Kaggle et **3,09992** en OOF, avec 75 % S8 et 25 % P22 partagé.

P33 a analysé les données officielles et les OOF archivées, sans entraîner de modèle. Trois pistes sont classées dans le [bilan](campagne_p33/BILAN.md) et le [protocole proposé](campagne_p33/PROTOCOLE_PROPOSE.md). La priorité est la cohérence technique entre version et champs structurés. Les interactions prix–usage viennent ensuite. Les groupes d’équipements restent une piste faible. [Résumé chiffré](campagne_p33/summary.json) · [Contrôles](campagne_p33/supplement.json).

Aucun résultat prédictif nouveau n’est établi. Les partitions 8173 et 9029, les références et soumissions restent préservées. Aucun envoi Kaggle, aucune opération Git. Attendre l’autorisation avant tout entraînement.

## P32 · CatBoost clôturé, S9 conservé

[Bilan](campagne_p32/BILAN.md) · [Synthèse](campagne_p32/SYNTHESE.md) · [Comparaisons corrigées](campagne_p32/combined_results.json). Le meilleur mélange CatBoost testé atteint 3,11705 contre 3,09992 pour S9. Aucun candidat ne passe les critères. S9 reste à 3,01505 sur Kaggle. Le passage avec prix explicites est exploratoire, ajouté après lecture du premier passage.

P31 est clôturée. Les mélanges 75 % S9 / 25 % P29 masse séparée et tronqué restent des candidates secondaires, sans promotion. [Archive](campagne_p32/archive_p31.json). Aucun entraînement sur les partitions réservées 8173 et 9029, aucune soumission ni opération Git.

## P31 · complémentarité clôturée

[Bilan](campagne_p31/BILAN.md) · [Synthèse](campagne_p31/SYNTHESE.md) · [OOF](campagne_p31/oof_aligned.npz) · [Résultats](campagne_p31/results.json) · [Clôture P30](campagne_p31/CLOTURE_P30.md). S9 reste la référence à **3,09992** en local et **3,01505** sur Kaggle. Le meilleur mélange P31 atteint 3,09148, sans gain suffisamment robuste pour proposer S10. P26 est une procédure adaptative et son choix final historique reproduit S8. Aucun entraînement, envoi ou opération Git. Les partitions 8173 et 9029 restent réservées.

## P30 · H3 clôturée, S9 conservé

[Bilan](campagne_p30/BILAN.md) · [Synthèse](campagne_p30/SYNTHESE.md) · [OOF](campagne_p30/oof_aligned.npz) · [Audit](campagne_p30/audit.json). S9 reste la référence publique à **3,01505**, avec **3,09992** de MAE locale. Le mélange inverse 50/50 sur les négociables obtient **3,18609**, en perte sur les cinq plis. Aucune promotion.

P29 est clôturée. La formulation censurée testée est rejetée, sans exclure tout mécanisme latent de censure. Les variantes à masse séparée et tronquée restent candidates secondaires. Leurs [OOF alignées](campagne_p30/p29_secondary_oof.npz) sont archivées avec [contrôle](campagne_p30/archive_p29.json). P28 reste suspendue. Les partitions 8173 et 9029 restent réservées. Aucun envoi, ajout Git, commit ou push. P31 n’a pas été lancée.

---

## P29 · H2 clôturée, S9 conservé

[Bilan](campagne_p29/BILAN.md) · [Synthèse](campagne_p29/SYNTHESE.md) · [Protocole](campagne_p29/PROTOCOLE.md). S9 reste la référence publique à **3,01505**, avec la recette effective **75 % S8 + 25 % P22 partagé** et une MAE locale de **3,09992** sur 220319. Le mélange censuré P29 obtient 3,11471. Le meilleur mélange à masse séparée obtient 3,09463, gain de 0,00529, insuffisant pour la sélection. La censure n’est pas établie par les données.

[P28 est suspendue](campagne_p29/ARCHIVE_P28.md) sans rejet définitif de H1. Les sorties brutes, corrections et calculs réutilisables restent dans l’archive P28 vérifiée. Les partitions 8173 et 9029 demeurent réservées. Aucun envoi, commit, ajout Git ou push. P30 n’a pas été lancée.

---

## P28 · H1, bilan incomplet

[Bilan scientifique](campagne_p28/BILAN.md) · [Synthèse](campagne_p28/SYNTHESE.md) · [Préenregistrement](campagne_p28/PROTOCOLE.md). S9 reste la référence publique à **3,01505**. La phase 0 confirme que la sélection finale d’alpha 1,5 ramène P25-bis à S8, donc le mélange envoyé équivaut à 75 % S8 et 25 % P22 partagé. La MAE locale fixe est **3,09992** sur 220319, contre **3,09403** pour la sélection adaptative par pli de P26.

Le budget de P28 a été atteint avec un seul pli externe sauvegardé. Après correction de la règle des prix fermes, la combinaison H1 obtient 3,27427 contre 3,28718 sur ce seul pli. Aucune validation cinq plis ni sélection de candidat. Les sorties brutes, le code exécuté et la correction sont conservés dans [P28](campagne_p28/). H2 et H3 restent en attente. S9, les anciennes références et les partitions 8173 et 9029 sont préservées. Aucun envoi ni opération Git.

---

## Historique au 15 décembre 2026

**Référence publique actuelle S9** — score Kaggle 3,01505, rang 9 communiqué par l’équipe, neuvième soumission. Gain de 0,02532 sur S8. [Résultat S9](submission9/kaggle_result.json) · [Recette](submission9/manifest.json).

La [transmission à Astra](transmission_astra_20261215/SYNTHESE.md) synthétise P0–P26, les limites et les pistes à examiner. [Questions stratégiques](transmission_astra_20261215/QUESTIONS_ASTRA.md) · [Inventaire et empreintes](transmission_astra_20261215/manifest_archive.json) · [Archive scientifique](transmission_astra_20261215/archive_scientifique.zip). Aucun entraînement supplémentaire. Les partitions 8173 et 9029 restent réservées.

Les sections suivantes conservent l’historique des décisions à leur date.

**Référence Kaggle actuelle, S8.** Score public **3,04037**, gain de **0,01697 point** sur S7. Rang 9e communiqué par l’équipe. Soumission 59895019. [Résultat archivé](submission8/kaggle_result.json) et [recette](submission8/manifest.json). S8 obtient **3,15345** en développement sur 170319. **P12 reste la référence locale historique** du mélange 50/50 S5/S6, MAE OOF **3,15903** sur 947123. Préserver S7 et S8. Toute nouvelle soumission, tout commit ou push nécessitent une autorisation explicite.

## Cadre et résultats

- Uniquement les CSV officiels du professeur. Aucun apport externe, Internet, API, connaissance automobile ou modèle préentraîné. En cas de doute, demander avant d’agir. Exclure `id`, `discount` et `n_messages` des prédicteurs. Préserver les originaux, les fichiers non suivis par Git et tous les résultats. Utiliser de nouveaux chemins.
- S7 est le mélange 50/50 archivé dans [le manifeste](submission7/manifest.json) et [le CSV envoyé](../submissions/submission7_blend_s5_s6.csv). Le contrôle officiel et la parité exacte des 3 000 moyennes ont réussi. Le score public **3,07324** vient de la cinquième soumission `decote_net`; voir [son manifeste](../models/references/kaggle_submission5_decote_net_20261214/reference_manifest.json). Huit soumissions au total selon le dernier relevé.
- S8 mélange 50 % de P20-A et 50 % de P20-D, soit 50/25/25 entre la branche A/B séparées, S5 historique et S5 diversifié. [CSV S8](../submissions/submission8_blend_AD.csv) · [finaliseur](submission8/prepare.py) · [résultat](submission8/kaggle_result.json).
- L’ancienne référence publique **3,31446**, soumission 59821327, reste archivée séparément [ici](../models/references/market_gap_submission_59821327/reference_manifest.json).
- [P0–P2](campagne_01/RAPPORT.md) · MAE moyenne historique de **3,18923** pour le candidat, contre 3,29586 pour la référence stricte et 3,29380 pour l’ancienne correction. Hybride **3,17557**. [Tableaux et ablations](campagne_01/bilan/TABLEAUX.md).
- [P3](confirmation_p3/BILAN.md) · MAE locale confirmée **3,20607** contre 3,29366 sur les partitions 731 et 1907. Gain 0,08758, IC apparié à 95 % [0,04469 à 0,13148], 10 plis gagnés sur 10. Ces partitions sont historiques et ne doivent pas servir à régler les nouveaux modèles.

## Reproduire le candidat figé

[Archive P3](confirmation_p3/decote_net_P3.zip) · [Empreintes et contrôles](confirmation_p3/audit.json) · [Dépendances](confirmation_p3/environnement.txt) · [Scores par pli et segment](confirmation_p3/mesures.csv). Depuis la racine, utiliser `.venv-windows\Scripts\python.exe` (Python 3.12.13). CatBoost est importé indirectement et absent de `pyproject.toml`. L’archive contient les sources et les prédictions hors pli. Pour recalculer dans une copie neuve, suivre les commandes du [bilan P3](confirmation_p3/BILAN.md). Les scripts sautent les NPZ existants. Pour consulter les résultats, aucun réentraînement nécessaire.

La recette exacte est l’appel `dec.compare(..., dec.ridge, dec.arms)` dans [confirmer.py](confirmation_p3/confirmer.py). Garder la sortie **`decote_net`**, deuxième branche avec `affiche=False`. La première branche sert de témoin. Passer uniquement le nom du candidat comme première branche activerait par erreur la cible affichée.

1. [validation.py](campagne_01/validation.py) · Mode `deux`. Prix < 1 000 multiplié par 1 000, cylindrée > 10 divisée par 1 000. Conserver originaux et indicateurs. Écart au prix affiché via [price_aux_fit](../kit/research_four_hypotheses.py), LightGBM L1 sur log1p, 350 arbres, 20 feuilles, taux 0,03.
2. [decote.py](campagne_01/decote.py) · `design` et `ridge`, alpha 1,5, solveur `lsqr`, tolérance 1e−6. Cible auxiliaire `log(prix_normalisé × (1 − discount/100))` uniquement dans le sous-ensemble d’apprentissage. Ajouter `marge_aux`, log du prix affiché normalisé moins log du prix net estimé hors pli.
3. [temoin.compare](campagne_01/temoin.py) orchestre les deux auxiliaires sur 5 plis, puis la médiane des négociables avec [HGB_PARAMS](../kit/research_features.py). Pour les résidus, reconstruire les variables et modèles dans 3 sous-plis de négociables, avec 3 plis auxiliaires internes. Appliquer [RESIDUAL_PARAMS](../kit/research_missingness_local_20261213.py) via `validation.correction`. Les deux HGB utilisent le quantile 0,5, respectivement 300 et 120 itérations. Conserver le plan de graines du code. Prix fermes à zéro, prédictions négatives ramenées à zéro.

## Archive et reproductibilité de la cinquième soumission

[Modèle sauvegardé](../models/decote_net_submission5_20261213.joblib) · [Métadonnées](../models/decote_net_submission5_20261213.json) · [CSV envoyé](../submissions/submission5_decote_net_20261213.csv) · [Manifeste officiel](../models/references/kaggle_submission5_decote_net_20261214/reference_manifest.json). Ne pas écraser ces fichiers lors des travaux P6.

Les paramètres et empreintes du candidat sont dans le manifeste de la cinquième soumission. Le score 3,07324 provient du leaderboard public; le score local indépendant retenu reste 3,20607. Ne pas ajuster les modèles directement au score public.

## Finalisation de toute future soumission, après accord

Créer un nouveau finaliseur à partir de `temoin.compare` acceptant explicitement train et test. La fonction actuelle indexe seulement le train. Fixer et consigner la graine du réentraînement complet avant calcul, sans sélection sur P3. Vérifier la parité sur un pli archivé avant l’ajustement final. Moyenner les cinq prédictions auxiliaires en espace logarithmique pour le test. Sauvegarder modèles, transformations, références de prix, paramètres et empreintes sous de nouveaux noms.

[L’ancien finaliseur](../kit/finalize_market_gap_submission.py) sert uniquement de guide pour les fichiers. Vérifier les 3 000 lignes `id,discount` dans l’ordre du test, identifiants uniques, valeurs finies entre 0 et 100 et zéros sur prix fermes. Exécuter localement `python -B -m kit.check_submission submissions/<nouveau_fichier>.csv`. Présenter le bilan et attendre l’accord d’envoi.

## Recherche suivante

### S9 — contrôle avant autorisation, historique

[Contrôle avant envoi](submission9/CONTROLE_AVANT_ENVOI.md) · [Recette et empreintes](submission9/manifest.json). Le CSV S9 passe le contrôle officiel. Le quota vérifié indiquait trois soumissions restantes. La sélection P25-bis sur toutes les données a choisi alpha 1,5 et reproduit S8 à 3,55e-15 près. La recette 50/25/25 équivaut donc numériquement à 75 % S8 et 25 % P22 partagé. Envoi suspendu dans l’attente d’une nouvelle autorisation. Aucun score Kaggle S9 n’a été obtenu. S8 reste la référence à 3,04037.

### S9 envoyée après autorisation

[Résultat officiel S9](submission9/kaggle_result.json) · [Recette](submission9/manifest.json). Kaggle affiche **3,01505**, un gain de **0,02532** sur S8. S9 devient la meilleure référence publique. La sélection P25-bis a choisi alpha 1,5 et reproduit S8 à la précision numérique. Le mélange demandé reste archivé à 50/25/25. Une seule soumission a été effectuée, avec deux soumissions restantes au moment de l’envoi. S8 et les anciennes soumissions sont préservées. P27 n’a pas été lancé.

### Clôture P25, P25-bis et P26

[P25](campagne_p25/CLOTURE.md) reste une candidate secondaire non confirmée. [P25-bis](campagne_p25bis/BILAN.md) obtient 3,11304 contre 3,12259 pour S8 sur 220319, avec deux plis favorables et un intervalle corrigé incluant zéro. La sélection Ridge utilise un substitut interne pour respecter le budget.

[P26](campagne_p26/BILAN.md) recommande pour une éventuelle confirmation le mélange 50 % S8, 25 % P22 partagé et 25 % P25-bis sélectionné. Sa MAE exploratoire est de 3,09403, gain de 0,02856 sur 5/5 plis, IC corrigé [0,00640 ; 0,05073]. Le gain reste sous le seuil de 0,03. Les plis 220319 ont déjà servi aux recherches. S8 demeure la référence Kaggle à 3,04037. Aucune confirmation n’a été lancée. Les partitions 8173 et 9029 restent réservées.

### Clôture P25 — capacité de S8

[Bilan scientifique P25](campagne_p25/BILAN.md) et [OOF alignées](campagne_p25/oof_aligned.npz). Sur les plis 220319, S8 obtient 3,12259, la capacité sélectionnée 3,11917 et le mélange fixe 3,11627. Le gain du mélange est de 0,00632, avec un intervalle corrigé de −0,00312 à +0,01576. Les critères de sélection ne sont pas atteints. S8 reste la référence Kaggle à 3,04037. P12 reste la référence locale historique.

Pour respecter le budget, la sélection interne a utilisé le HGB principal de la branche A comme approximation du mélange complet. Les résultats externes évaluent ensuite les trois branches. La recherche sur alpha Ridge et les autres paramètres est différée. Les tentatives interrompues, le coût et les limites sont documentés dans le bilan. Les partitions 8173 et 9029 et les archives S8 restent réservées.

Les décisions ci-dessous sont historiques. S8 est la référence publique actuelle. [P22](campagne_p22/BILAN.md) a comparé les variantes séquentielles à S8 sur 220319. Le mélange atteint 3,10272 contre 3,12259 pour S8, avec un gain de 0,01987 sur seulement 2/5 plis et un intervalle corrigé incluant zéro. Conserver S8. Aucun envoi supplémentaire.

P22 est archivée comme candidate secondaire prometteuse, non confirmée. Les cinq OOF et probabilités restent dans [P22](campagne_p22/BILAN.md). [P23](campagne_p23/PROTOCOLE.md) étudie la valorisation hiérarchique et sa fiabilité sur les mêmes plis.

[Clôture P22](campagne_p22/CLOTURE.md) · [Bilan P23](campagne_p23/BILAN.md). P23 n’a pas franchi les critères. S8 reste la référence publique à 3,04037, rang 9 communiqué. Le mélange P23 obtient 3,12746 contre 3,12259 pour S8 sur 220319. Les OOF P23 sont archivées. Ne pas lancer P24 sans autorisation.

[Clôture P23](campagne_p23/CLOTURE.md) · [Bilan P24](campagne_p24/BILAN.md). Le boosting L1 one-hot atteint 3,21309 et le mélange prioritaire 3,15081 contre 3,12259 pour S8 sur 220319. Aucune variante retenue. Les OOF et les ablations sont archivées. S8 reste la référence Kaggle à 3,04037. Aucun envoi, commit ou push. P25 n’a pas été lancé.

[P20-A](campagne_p20/BILAN_P20_A.md) a testé la décomposition de l’auxiliaire sans franchir le seuil de gain. [P20-B](campagne_p20/BILAN_P20_B.md) a mesuré la variance des partitions internes et l’ablation du correcteur. Retirer la correction perd 0,03744 point sur 5/5 plis. Diversifier les corrections perd 0,00122 point en moyenne. P12 reste la référence locale, S7 la référence Kaggle.

[Clôture P20-B](campagne_p20/CLOTURE_P20_B.md) précise que seule la partition du correcteur était diversifiée. [Protocole P20-C](campagne_p20/PROTOCOLE_P20_C.md) décrit l’essai à noyau.

[P20-C](campagne_p20/BILAN_P20_C.md) est terminé. Le noyau quantile obtient 3,49269 et son mélange avec P12 3,27746 sur 170319, contre 3,19155 pour P12 sur ces mêmes plis. Conserver P12 et son correcteur. S7 reste la référence Kaggle à 3,05734.

[P20-D](campagne_p20/BILAN_P20_D.md) a diversifié toutes les partitions internes de S5. Le mélange des deux S5 atteint 3,17432 contre 3,19155 pour P12 sur 170319, avec un gain de 0,01723 et un intervalle simultané incluant zéro. Le seuil de 0,03 n’est pas atteint. Conserver P12.

[Clôture P20-D](campagne_p20/CLOTURE_P20_D.md) · [P21-A phase 1](campagne_p21/BILAN_P21_A_PHASE1.md) a comparé les mélanges fixes des archives. A/D 50/50 obtient 3,15345 contre 3,19155 pour P12 sur 170319. La [phase 2 proposée](campagne_p21/PROTOCOLE_P21_A.md) attend une autorisation de calcul. P12 et S7 restent figés.

[Clôture P20-C](campagne_p20/CLOTURE_P20_C.md) · [Protocole P20-D](campagne_p20/PROTOCOLE_P20_D.md) pour la diversification de toutes les partitions internes de S5.

La campagne [P6](campagne_p6/BILAN.md) a testé deux nouvelles corrections sur les plis de développement 424242. Elles ont toutes deux perdu face au `decote_net` de référence; aucune confirmation n’a été lancée. Les partitions 8173 et 9029 restent réservées. N’utiliser que les données officielles, sans modèle préentraîné ni `n_messages`.

Le P3 ci-dessous documente les anciennes pistes en attente à la date de la confirmation; les travaux P4/P5/P6 plus récents priment pour choisir les prochaines expériences.

**Pistes écartées dans les variantes testées** — conversion directe du prix net en remise, médiane par seuils 0 et 0,3, exceptions aux prix fermes, imputation ponctuelle du kilométrage, spécialistes isolés, KNN et distillation des messages. Consulter les ablations avant de les reprendre.

**Priorité** — 492 négociables de 2011 ou avant sans kilométrage. MAE P3 de 6,81163 contre 6,74501, gain incertain. [Diagnostic descriptif P2](confirmation_p3/diagnostic_P2.csv). Aucune de ces trois pistes n’a été entraînée dans P3.

1. Propager plusieurs quantiles de kilométrage plausibles dans la décote et comparer à une estimation sans km. Vérifier sur les vrais manquants.
2. Modéliser les régimes de négociation avec partage partiel entre vendeurs. Les remises ≤ 0,3 % concernent 44,6 % des professionnels et 13,0 % des particuliers de ce segment.
3. Tester une référence hiérarchique quand la version manque, à année, prix et type de vendeur comparables. Mesurer aussi les pertes éventuelles sur km connus. Réserver de nouveaux plis de confirmation.
