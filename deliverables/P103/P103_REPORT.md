# P103 — Market comparables and segmented MAE experts
Date: 2026-12-19. Exploration on the official training dataset; no Kaggle submission.

## Executive result
The P103 experiments reveal a conditional gain on the reused, seller-grouped OOF partitions. No independent confirmation set is available. The requested large jump has not yet been reached.

| Candidate | Repeated OOF MAE | Gain vs P100 | Gain vs P102 PLUS | Folds won vs P102 PLUS | Seller bootstrap gain vs P102 PLUS (95%) |
|---|---:|---:|---:|---:|---|
| P100 | 2.66333966 | 0 | — | — | — |
| P102 PLUS | 2.65294980 | 0.01038987 | 0 | — | — |
| P103 INDUCTIVE | 2.64162112 | 0.02171855 | 0.01132868 | 10/10 | [0.00072275, 0.02223111] |
| P103 TRANSDUCTIVE | 2.63316449 | 0.03017518 | 0.01978531 | 10/10 | [0.00897505, 0.03131742] |

Transductive variant: gains vs P100 by seed 0.02768951 and 0.03266084; seller-bootstrap [0.01666814, 0.04354881]. Inductive: 0.01886069 and 0.02457640; [0.00835386, 0.03490654]. Bootstrap clusters by seller and averages the two OOF gains of each unique observation before resampling. These intervals condition on selected routes and fitted predictions, do not correct for repeated model search, and are not evidence on independent data. The two seeds reuse the same 5,000 targets, not 10,000 independent observations. No public leaderboard feedback was used. Do not infer test MAE from OOF.

## Method and evidence
All five original families and the additional inductive varying-coefficient ablation ran on ten external folds; 1,000 queries per fold. Alignment of index, target, original P100 and fold verified. Explicit n_messages and id forbidden as predictors; seller identity used exclusively for exclusion and groups. No external data; no test targets.

1. Honest risk forest: fits partitions with one group-disjoint subset of reference sellers, estimates action risk/CDF/residual in the complementary groups, and averages. Global gains negligible. Private-flex missing km best explored correction improves 0.001667 global MAE with 9/10 wins. Not included to limit selection.
2. Comparable-car graph: four neighborhoods built from specifications, mileage, geography and price-conditioned mileage proxy. 117 market features (price rank, price anomaly, neighbor support, local vs national pressure, presentation and options). Excludes the same seller. Inductive graph uses only outer reference covariates; transductive graph uses all 8,000 official observable rows. Graphs never see discount values. A fixed convex blend at 30% for negotiating dealers and negotiating private sellers with known mileage gave 2.641905 vs 2.652950; 10/10 folds, conditional gain interval [0.003932, 0.018274].
3. Strictly label-nested raw mixture/router: six experts rebuilt for each inner seller GroupKFold, risk or CDF weights estimated using inner OOF. Raw mean CDF pool 3.185637; best risk router 3.143835 (0.041802 improvement over weak raw pool); worse than P100. Raw censored expert 0 is useful only as a complementary price-firm specialist. The transferred changes to historical P100 do not reconstruct a fully nested P100.
4. Hedonic manifold: GroupKFold(5) auxiliary conditional price quantiles, text-aware trim hedonic regression, conditional mileage; no discount labels. Transductive all-official-covariates only. Graph + hedonic correction at 30% improves P102 PLUS by 0.007155 global MAE among negotiating private sellers with observed mileage (9/10 wins).
5. Varying-coefficient graph LAD: relative change modeling, target original MAE weighted by movement scale, regularized regime interactions and PCA. Transductive varying specialist at 30% for negotiating dealers improves P102 PLUS by 0.008000 global MAE, 10/10 wins. Inductive same route also tested.

## Selected tree (both versions)
Start with P102 PLUS. Routes are mutually exclusive; each selected expert contributes 30%, P102 PLUS 70%. No extrapolation.
- Firm price: raw censored expert (inductive).
- Negotiating dealer: regime-interacting graph LAD, directly weighted for MAE.
- Negotiating private + known km: hedonic + graph LAD (transductive) or inductive market graph LAD (inductive).
- Negotiating private + missing km: retain P102 PLUS unchanged.

| Segment (unique) | P102 PLUS | P103 transductive | Segment gain |
|---|---:|---:|---:|
| Firm (1206) | 1.875931 | 1.856735 | 0.019196 |
| Negotiating dealer (1435) | 2.944355 | 2.916481 | 0.027875 |
| Negotiating private, known km (1949) | 2.399444 | 2.381088 | 0.018356 |
| Negotiating private, missing km (410) | 5.123683 | 5.123683 | 0 |

## Candidate files and decision
Both test CSVs are generated, exact sample submission IDs in order, 3000 rows, unique, finite [0,100], exact replay of chosen routing. Integrity JSON includes SHA256. **Neither has been submitted.** The safest new exploratory candidate is INDUCTIVE: its new specialists use only train comparators. TRANSDUCTIVE is an experiment only until the competition explicitly permits learning from unlabeled official test covariates (including graph and auxiliary model construction). The local starter README directs to official competition rules; those were not verified here. Legacy P100 reconstruction still uses reference proxies and historical features, not an exactly nested full pipeline. P103 is data-selected; comparisons are not independent.

## Next high-value target
Private negotiating ads with missing km: 8.2% of training rows but 15.96% of P103 error (0.42014 of global MAE); reducing this segment by 1.22 would reduce overall MAE by 0.10 if other segments unchanged. This is a target, not an achieved or expected gain. Existing generic graph/forest and latent approaches did not solve the segment; do not repeat model sweeps. Next examine whether the missingness mechanism can be learned from the observed kilometers and price/trim/age context: estimate seller-disjoint conditional distributions of mileage, simulate masking with matched observables, model residual discount distributions under several plausible MNAR mechanisms, and compare their integrated conditional medians. Use held-out seller groups and quantify uncertainty, not a point imputation. The 410 naturally missing rows alone may be insufficient for a major gain.
