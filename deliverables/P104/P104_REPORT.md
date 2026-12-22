# P104 — Masked transport, net-price comparables, structured interaction and risk routing
19 December 2026. Objective: reduce MAE materially while preserving P103 as reference. No Kaggle submission. User confirmed no P103 submission; the latest known public score remains the earlier P96 screenshot, not an updated leaderboard.

## Results (executed)
81 new prediction variants across seven families, each completed on all ten historical outer folds. One previously evaluated P103 forest leaf expert is carried over for the previously unchanged private-negotiable missing-km segment. All rows aligned (indices, targets, fold, original baselines). 8,470 blend/segment evaluations, exploratory on reused historical OOF; not 8,470 independent trials. No test labels or public score used for selection.

| Candidate | Repeated OOF MAE | Gain vs corresponding P103 | Folds won |
|---|---:|---:|---:|
| P100 | 2.66333966 | — | — |
| P102 PLUS | 2.65294980 | — | — |
| P103 inductive | 2.64162112 | — | — |
| P103 transductive | 2.63316449 | — | — |
| P104 guard-only inductive | 2.63995370 | 0.00166742 | 9/10 |
| P104 guard-only transductive | 2.63149707 | 0.00166742 | 9/10 |
| P104 selected inductive | 2.63518705 | 0.00643407 | 9/10 |
| P104 selected transductive | 2.62802395 | 0.00514054 | 9/10 |
| P104 aggressive inductive (OOF only) | 2.63352680 | 0.00809432 | 8/10 |
| P104 aggressive transductive (OOF only) | 2.62662877 | 0.00653572 | 9/10 |

The gain in the selected transductive model is 0.195% of P103T MAE; a major leap is NOT demonstrated. Aggressive differs only by using 100% of the learned risk correction on negotiating dealers with missing km instead of 50%; it is not selected or replayed on test. Selected inductive seed gains: 0.00688475, 0.00598339; conditional seller bootstrap 95% [0.00218865; 0.01092376]. Selected transductive seed gains: 0.00601964, 0.00426144; conditional seller bootstrap [0.00061985; 0.00988231]. Bootstrap averages per-row gain across the two seeds, then samples seller clusters (5000 draws). It conditions on candidate selection and the fitted OOF predictions; repeated searching invalidates an interpretation as independent confirmation.

## Experiments and decisions
1. Masked transport: 18 ordinal, censored and HGB median models, mileage-free response features, group-crossfit logistic missingness propensity, inverse odds transport and sensitivity tilt high/low known mileage residual. Propensity AUC around .826–.836 across folds. The best tested 10% correction on all missing rows decreases global reference performance by 0.002865 (inductive); no selected response. This does NOT identify the unobserved mileage mechanism. All tests conditional on observable covariates only.
2. Net graph: 15 variants of reference-supervised net-price comparables. Net price reconstructed from reference asking price and reference discount, no independent observed transaction price. Four neighborhood types, group-crossfit features, local regression of log net minus log asking price, weighted quantiles and gate/atom frequencies. The matched graph-only ablation and new features fail to offer a global gain. Best local old-dealer-known gain 0.001330, only five wins. Not selected.
3. Field factor: six models with rank-4/6 factored interactions across vehicle, seller, market, geography and historical prediction shape, smooth absolute-risk objective or threshold-varying CDF offsets. Global variants lose; best local gain below 0.001. Not selected.
4. Anchor alignment: ten variants, approximate nested P103 reference predictions using the raw firm specialist, P103 market specialists, and two available P102 corrections. Mean reference P100 proxy MAE 2.973723, new P103-like proxy 2.964916; improves nine of ten reference samples. Proxy still much worse than true external P103 (2.641621). Matched control changes only reference anchor; global variants lose. Exact P103 nesting still unresolved.
5. Trim text: eleven sparse MAD/LAD variants including explicit no-text ablation; word/character TF-IDF, parsed power/engine/trim facts, SVD, token-regime interaction. Direct conditional gain on negotiated dealers 0.001153 at weight .2, seven wins; no robust global gain. Not selected.
6. Spatial TV: eight piecewise spatial fields, quantile lattice grids 5x5 and 7x7, shared regime surfaces, graph total-variation regularization instead of smooth elliptical hotspots. Best local inductive gain 0.000672; no robust global gain. Not selected.
7. Risk gate: thirteen variants on approximate aligned anchor. Four base residual experts rebuilt on inner GroupKFold; MAE gain of 12 candidate actions learned with ridge, a depth-3 tree or HGB. The gate sees only reference labels and query features/predictions. No label feedback from query. Best localized gains: old known mileage ridge150 at movement penalty .08 and weight .5 gives 0.002767 (9/10); negotiating dealer missing mileage tree3 at penalty .16 and weight .5 gives 0.002000 (7/10). For transductive variant, these inductive-anchored gate actions are blended with P103T as evaluated, not independently fitted on P103T.

## Selected rule
Start from matching P103 variant. The three masks are disjoint.
- Private, negotiable price, km missing (410): conservative carry-over from honest forest P103 (relative_cdf5_risk_0.0), full action. It often elects no change.
- Age >=12, km known (471): 50% previous candidate + 50% risk gate ridge150_0.08.
- Dealer, negotiable price, km missing (224): 50% previous candidate + 50% decision-tree risk gate tree3_0.16.
- All other ads unchanged.

| Segment | P103T MAE | P104T MAE |
|---|---:|---:|
| Private negotiable missing km | 5.123683 | 5.103349 |
| Old known km | 3.913449 | 3.895618 |
| Dealer negotiable missing km | 6.162352 | 6.122319 |

## Validation correction and limitations
Important correction to P103 report wording: the outer historical folds are NOT seller-disjoint. The actual number of shared seller IDs is 100–112 per fold; grouping/exclusion is enforced for newly generated inner OOF features and comparator pools. Twenty-four or more historical selection campaigns have reused these labels. All two-seed OOF metrics describe the same 5000 rows twice, not 10000 independent observations. The original P91 parity failure and proxy mismatch remain unresolved. No external data; no n_messages; id only alignment; seller_id only grouping/exclusion. New specialists are inductive. P104 transductive inherits P103 transductive graph using observable official test covariates; confirm competition permission before using it. The inductive candidate is safer wrt that issue.

## Next research direction (not executed)
The sought 0.10–0.30 jump has not been obtained. Most new models are globally worse, and a sieve of small correction sweeps is no longer justified. Prioritize exact P83 historical CDF/teacher reconstruction in the original environment, and a full honest nested P103/P104 pipeline; the remaining proxy gap is around 0.323 MAE (not a possible gain estimate). A genuine new signal is necessary for a major jump. The target's true data-generating mechanism is not identified from the CSV. Recovering exact CDFs, stronger raw learner pretraining if competition rules permit, and true held-out seller groups would allow a more informative test of learned routing. Do not use seller IDs, row IDs, future information, or unavailable columns to extract target values. Descriptive seller-group residual correlation is near zero: among 2043 repeated-seller train ads, aggregate residual vs mean of other same-seller residuals correlation 0.003, sign correlation 0.016; no compelling group-level signal. No seller-specific prediction was made.

## Deliverable scope
Incremental checkpoint, includes code, ten-fold predictions, logs, OOF selections, report, and test CSVs and integrity metadata. Depends on P92–P103 archived features and code. All test candidates exploratory and not submitted. See selected integrity JSON.
