# P108 — Shared ordinal distribution boosting, 20 Dec 2026
## Imported P107
Both user archives P107.zip and p107_work.zip passed CRC. 17/19 referenced artifacts available and matching manifest SHA-256, including forwarded parity JSON; p107_results_group/config.json and fold_1.csv not received. Aligned partial OOF 1342 rows independently reproduced CatBoost median 3.56464203 vs 3.21437829 control. CatBoost and LightGBM not installed here; the original CatBoost hurdle remains **not run**. TabPFN not allowed per HANDOVER. Do not circumvent local execution restrictions.
## P108
New joint distribution learner on seller-disjoint P106 folds 1/3. Raw + P103 inductive comparable graph; smooth multinomial ridge over ordinal bins with exact 0/.3 atoms, shared multivariate tree boosting of logits, CE vs CE+.20 CRPS. P108 fixes bin support, 120 depth-3 trees, .11 shrinkage, 50% CDF pools in advance. Empirical within-bin tail distributions use outer reference only. Finite-difference gradient check errors 7.66e-7 and 6.39e-7. Warm starts all reached 160-iteration cap (not convergence), scores pertain to this finite budget.
- P106 matched control 3.208997984 (2205), CE boost 3.368395, CRPS boost 3.282159; 50/50 CDF pool CRPS 3.202838 (gain .006160).
- Per fold pool CRPS 3.193391 vs 3.214378 (gain .020988) and 3.217528 vs 3.200631 (loss .016897). Global stop gate failed.
- Old known km wins .193212 and .207565 per row; missing-km negotiating subsegments also positive on both pilots. New exploratory P109 route frozen after seeing these segment metrics; see separate report. This is not the preregistered P108 global result.
## Error budget
P104T repeated OOF MAE 2.62802395 = integral of per-threshold classification disagreement (absolute distance between prediction and label). Median point forecasts are not expected to be unbiased in mean. On both historical seeds, threshold interval [5,16] contributes 1.32610679 (50.46% of total MAE); [8,12] alone .511184. This describes where errors accumulate, not a guarantee of recoverability.
No Kaggle submission or new test candidate.
