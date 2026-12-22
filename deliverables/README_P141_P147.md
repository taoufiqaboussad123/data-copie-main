# P141–P147 checkpoint — 20 December 2026

## Decision
No new champion, no test predictions or submission. P104 transductive remains last reported Kaggle champion 2.67968, rank 5 (leader 2.32290, user screenshots). P104 historical repeated OOF 2.62802395, not seller-disjoint and not directly comparable to the group pilot protocol (P133 group five folds 2.914703). These partitions have been used extensively: all comparisons exploratory, bootstrap intervals conditional on predictions; they do not account for model selection or retraining. P104 transductive deployment subject to competition rules. No external data, n_messages, ID predictor, seller identity predictor introduced. Seller used for group exclusion/bootstrap.

## P141
Continuous odometer posterior, 12 quadrature nodes, known-only nonlinear ordinal response, masked/median/marginal/natural-missing controls, ref-only inner group OOF and P110 raw anchor calibration. Pooled group pilots n=2205, champion 2.967472 vs marginal route 2.978941; missing-flex n=290, champion 6.379662 vs 6.466861. Historical n=2000 repeated rows across both seeds first fold, champion 2.600324 vs 2.627191; missing-flex n=233 repeated rows, champion 5.247116 vs 5.477726. No gate passed. P110/P141 OOF fits exclude query labels, but reference features have cross-dependence within reference; not a P139 fully independent nested chain.

## P142
Density correction through odds of missingness given candidate Y and X, odds learned only on reference observed targets, applied to fixed hypothetical Y grid. Not latent mileage identification. Group pooled smooth masked route 2.978671 (control 2.967472), missing 6.464807 vs 6.379662. Historical 2.625805 vs 2.600324, missing 5.465829 vs 5.247116. No gate passed.

## P143
Use reference-aligned proxy P103 for residual fitting, apply correction to actual historical P104T query anchor. P103 proxy is not exact champion and has inherited indirect reference dependencies. Reference-only smooth LAD; compact context, P110 shape, latent branch contrasts. Half latent action 2.614313 vs 2.600324, full 2.635993. Missing-flex 5.367187 and 5.553287 vs 5.247116. No gate passed.

## P144
Observed-mileage test on 1346 natural known flex rows of group folds 1/3. Same model with measured km 3.806967 vs integrated posterior 3.861766, gain .054799 [-.004125,.113627]. Among 338 high missingness propensity known-km cases, 5.457009 vs 5.528927, gain .071919 [-.104785,.240239]. Posterior median km MAE 20,986 vs age-based 24,465; central 80% interval empirical coverage 81.95%. Not a bound, no actual mileage for genuinely missing rows, no causal identification of MNAR. Do not mistake the conditional observed-km diagnostic for a deployable improvement.

## P145
Within each original historical holdout fold, three seller-disjoint calibration subdivisions test residual predictability with blocks of observable features. Labels from other subdivisions of original holdout are used; only diagnostic, not deployable fully nested champion. All 10 original folds, 5000 unique cases repeated twice. Context 2.657424 vs 2.628024; no added block improved global champion. Missing-flex 5.463364 champion, best missingness diagnostic 5.483580. Do not promote.

## P146
Exact threshold integral of absolute error, 10000 repeated OOF rows for P104, 5000 unique. Contributions: 0–.3 .050551; .3–2 .293498; 2–5 .506192; 5–10 .728887; 10–15 .520781; 15–20 .298688; 20–30 .207467; 30–45 .021959. 5–15 contributes 1.249668 (47.55%). Missing-flex 5–15 contributes .317436 globally. Underprediction exceeds overprediction in upper bands but this does not imply raising point medians; band sums are not attainable gains. No predictive model.

## P147
Independent threshold specialists using same P110 reference raw CDF/compact context as P116, weighted binary classification with monotonic raw-CDF input; isotonic projection for valid CDF. P133 group pilots n=2205, 2.967472 vs specialist pool 3.088449, blend 3.015234, middle-band 2.998252. Middle-band gain -.030780, conditional bootstrap [-.057606,-.000418]; both folds degrade. No extension. This tests fixed cuts, HGB independent experts and prescribed blends, not all possible conditional distribution learners.

## Reproduction and next step
Extract into previous repository preserving existing files. This is incremental; earlier P92–P140 dependencies and official data are required. Source and OOF/CDF artifacts for all actual experiments are provided under p141_work through p147_work and deliverables/P141–P147. Run scripts from repository root, Python 3.12 and versions in environment file. Use a fresh copy or back up the experiment directories before rerunning scripts, since most runners write pilot files. P141 summarizer aggregates P141/P142/P143/P147 and checks official row IDs/targets/sellers. Verify MANIFEST_SHA256_P141_P147.csv before using. No test submission file.

Priority: run existing P139 parity-only on historical P110 environment, then real nested LightGBM residual field if parity passes. P135 independently nested residual transfer gained .055178 against P116 across five group folds but did not beat P133. P139 actual training unexecuted locally (LightGBM unavailable). Neither current data nor diagnostics guarantee a .35678 public gain. Avoid additional arbitrary post-calibration or imputation sweeps without a new raw predictive signal.
