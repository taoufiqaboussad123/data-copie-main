# Checkpoint P135–P140 — 20 décembre 2026

## Decision
P104 TRANSDUCTIVE remains the historical champion: historical OOF 2.62802395, user public 2.67968 (rank 5 in last supplied screenshot, leader 2.32290). No Kaggle submission, no test prediction generated. P133 remains the best *full* exploratory seller-disjoint group benchmark, 2.914703. Do not compare historical and group MAEs directly. Reused partitions and conditional seller-bootstrap intervals do not provide independent confirmation. Competition rules must allow P104's inherited transductive covariate use.

## Results

### P135 — genuinely nested spatial signal
Independent compact ordinal HGB with native categories and monotone threshold CDF; two deeper seller-disjoint raw fits for each of 3 inner reference folds; meta HGB learns calibration only from inner reference OOF raw scores. Each reference residual excludes held-out seller's entire raw and meta chain. Spatial regression fitted on outer reference residuals, with same-seller exclusion; cross-dependence among residuals used for field weights remains possible but no outer labels used.

P135 initial pilots 1/3 (2205 unique rows):
- Raw pool 3.336719; meta pool 3.246155; corrected pool 3.177688. Gain correction .068468 [.044364,.096686].
- Corrected standalone 3.430827 vs meta standalone 3.556829, gain .126002 [.079786,.181742].
- Transfer of independently nested residual field onto frozen P116 CDF + P106 pool: 2.976001 vs P116 pool 3.029881, gain .053880 [.033712,.076991]. P133 control 2.967472, so no promotion.
- The preregistered .03 gain vs P133 failed. Extension to other folds explicitly exploratory and undertaken only to measure robustness of nested signal, not as promotion. Same method, no changes.

Full 5 group folds:
- Corrected standalone 3.443149 vs matched meta 3.559082, gain .115932 [.085591,.148432].
- Corrected pool 3.153789 vs matched meta pool 3.220029, gain .066240 [.049171,.084331].
- Transfer P135 2.920671 vs P116 2.975849, gain .055178 [.041517,.070169], all five folds positive. vs P133 2.914703, loss .005968, gain CI [-.012548,.000286].
- Known-km negotiable segment, n=3160, transfer 2.706662 vs P116 2.786472 gain .079810 [.060563,.100632].
- P135 raw learner is substantially weaker than P110/P116, so no replacement. P135 demonstrates a spatial gain using independently constructed fully nested residuals, with limitations above, not that P133 itself is completely nested.

### P136 and P137 — same 2205 group pilots, P133 baseline 2.967472
P136 empirical covariance kriging (PSD Gaussian + Mexican hat high-pass, city shrinkage, different-seller pair moments). Kriging pool 2.962823, gain .004650 [-.009390,.018971]; equal pool with P133 2.963973 gain .003499 [-.003960,.011132]. No extension.
P137 conditional hurdle logit field with separate probability of zero, atom .3 given positive and conditional tail, Fisher curvature normalized; BCE weights per regime. Full pool 2.961736 gain .005736 [-.013238,.023490]; average with P133 field 2.960807 gain .006665 [-.002728,.016525]. Gate-only and tail-only worse. No extension.
P136–P138 use existing P131 meta OOF residuals, which are not fully nested P110+P116: indirect reference dependencies remain. Outer query labels unused in fitting.

### P138 — actual selected P103T spatial LAD experts
Both historical seeds first fold, 2000 repeated predictions (1799 unique announcements). Reproduce selected core routes: all parity errors <=7.11e-15 (required <=1e-8). This is NOT P83 / P22 CDF parity. Add relative anchor-based response spatial CDF features directly in dealer and private experts, same model parameters and original downstream route. Frozen other branches and inherited historical features. P104T pilot 2.600324 -> 2.597216, gain .003109 [-.000856,.007399]. Both seeds positive, insufficient. Historical outer folds not seller-disjoint.

### P139 — portable runner (NOT fully executed)
Original repository P110 LightGBM runner, requiring exact raw archive parity <=1e-8 for outer and all 3 inner raw predictions, P116 float32 replay <=1e-6, then 6 extra raw subfits of original model. The local self-test succeeded and archived-math replay on group 1/3 exactly reproduces P116/P133 to within ~2.981e-8 (float32). LightGBM unavailable locally, so actual raw parity and P139 training not tested. User can run in original environment, see deliverables/P139/README_P139.md. No claim of recovering P83.

### P140 — descriptive error diagnostic
In negotiable known mileage segment, compare normalized clipped signed residual pair products within the same outer fold, city, different sellers (0–.004/.004–.008/.008–.015/.015–.025 degrees):
- Group P116: .1485/.1688/.1000/.0551.
- Group P133: .1252/.1384/.0682/.0365.
- Historical P104T: -.0860/.0282/.0181/.0014.
These are descriptive pair products, not independent observations or causal comparisons (different split protocols, same historical rows repeated twice). Suggest much of the spatial signal may already be absorbed by historical P104; continuing only geographic tuning has limited plausibility for a major gain.
P104 error budget on 5000 rows, average absolute errors across seeds:
- private negotiable known km: n=1949, MAE 2.380867, contribution 35.31% of total loss.
- dealer negotiable known km: n=1211, MAE 2.311998, contribution 21.31%.
- firm: n=1206, MAE 1.854235, 17.02%.
- private negotiable missing km: n=410, MAE 5.103349, 15.92%.
- dealer negotiable missing km: n=224, MAE 6.122319, 10.44%.
Missing-km negotiable = 634/5000 (12.68%) and 26.36% of error. A purely hypothetical 1.5 MAE local reduction would give .1902 global gain, not a result or guarantee. Previous P104 masked transport failed; do not repeat unchanged.

## Reproduction
Incremental archive, needs preceding P92–P134 checkpoint caches and official repo. Extract into a copy of repository; paths preserved, scripts may overwrite new-stage outputs when rerun. All comparisons and diagnostics saved.
```powershell
python p135_work/run.py 1 3
python p135_work/run.py 2 4 5
python p136_work/run.py 1 3
python p137_work/run.py 1 3
python p138_work/run.py
python p135_work/summarize.py 135 --pilot
python p135_work/summarize.py 135 136 137
python p140_work/diagnose.py
python deliverables/P139/p139_nested_p110.py --self-test
```
See P139 README for actual command (new output dirs only). Cached math check uses scratch's artifacts/data and p111_work/p110_import layout.

## Next (P141; not executed)
Prioritize a structural alternative for the high-error negotiable missing-km examples. Instead of plugging in a point imputed km or using previous inverse-odds transport, model a distribution over latent log-mileage conditioned on observable covariates, with stochastic draws from a reference-only censored/mixture distribution. Learn an explicit residual distribution expert for the missing segment, compare against matched missingness-aware model with same features; account for non-identifiability of MNAR by sensitivity and validation exclusively on naturally missing examples. This is an empirical direction not a guaranteed gain. Need strong reference CDFs (P139 prerequisite only for spatial residual validation, not necessarily for P141); no extrapolation about target from leaderboard feedback. Do not use row/seller identity or n_messages as a feature, no external data, no test labels. Historical P83 parity remains unresolved.
