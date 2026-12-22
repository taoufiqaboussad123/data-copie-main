# S12 — Préparation locale

Le CSV est [submission12_pit_geo_blend.csv](../../submissions/submission12_pit_geo_blend.csv). Aucune soumission Kaggle n’a été effectuée.

## Recette

T4 = 0,5 × S11 + 0,5 × T3, avec S11 reconstruit sur les 5 000 annonces. T3 utilise la distribution P22 et les PIT randomisés de trois sous-plis internes, graine 830219 et randomisation 830830. Les voisins sont dans la même ville, d’un autre vendeur, à moins de 0,04°, au plus vingt. Le poids global est 5 et les poids locaux sont unitaires. Les prix fermes conservent S11. Les paramètres détaillés, versions et empreintes figurent dans [manifest.json](manifest.json).

## Vérifications

- Deux entraînements complets indépendants ont produit des tableaux de prédictions identiques, y compris les PIT et les quantiles. S8 reproduit exactement son archive. S11 concorde à 3,55 × 10⁻¹⁵ près.
- Les cibles du test ne sont pas disponibles aux modèles. Les PIT d’apprentissage proviennent de sous-plis disjoints. Le voisinage utilise uniquement les cibles d’entraînement. `n_messages` a été retiré à la lecture.
- Le contrôle officiel accepte les 3 000 lignes, les colonnes `id,discount`, les identifiants dans l’ordre du kit, sans doublon, valeur manquante ou infinie.
- L’affinité CPU a été limitée à 11 processeurs logiques, soit au plus la moitié de ceux accessibles. Seuls les fichiers officiels ont été utilisés.

## Distribution

La prédiction S12 moyenne vaut 4,26518 %, avec un minimum de 0 et un maximum de 23,58913 %. Pour S11, la moyenne vaut 4,13349 %. L’écart absolu moyen est de 0,52789 point et l’écart maximal de 7,37503 points. Les détails figurent dans [verification.json](verification.json).

## Segment à surveiller

Sur les validations P83-quater, les anciens véhicules négociables sans kilométrage perdent 0,12106 et 0,02453 point de MAE selon la graine. Le test contient 289 annonces de ce segment. Leur différence absolue moyenne avec S11 est de 1,06502 point. La remise réelle du test est inconnue, donc ce changement ne mesure aucun gain ou perte de MAE sur le test. Aucun ajustement n’a été effectué.

SHA-256 du CSV final `e92c5bb4b063e7f35d88f10dd9da7fddc0b4f6b35e8a2794b9144b792e863224`.
