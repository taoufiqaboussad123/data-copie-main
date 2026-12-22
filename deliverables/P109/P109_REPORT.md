# P109 — Targeted CRPS route, 20 Dec 2026
After P108 global rejection, freeze new route based on previously identified high-error populations and pilot segment scores: old (2019-reg_year>=12) known mileage, or negotiating missing mileage. Equal mixture of fresh CRPS CDF with P106 only on this mask; unchanged otherwise. Fit same CRPS model on remaining group folds 2,4,5 without tuning. No test labels/covariates. P106 matched baseline on all 5000 IDs.
| Scope | Control | P109 | Gain | Positive folds |
|---|---:|---:|---:|---:|
| Pilot 1/3 (post-hoc selection) | 3.208998 | 3.178376 | .030622 | 2/2 |
| Extension 2/4/5 | 3.084888 | 3.077776 | .007112 | 1/3 |
| Complete 5 group folds | 3.139621 | 3.122141 | .017480 | 3/5 |
Conditional seller bootstrap 95% full gain [-.002701,.038194]; extension [-.019024,.035191]. Route changes 1105 rows; freeze not upheld by remaining folds and predeclared >=.03 / >=2 of 3 extension criterion failed. Do not promote model or test on historical P104 for this branch. Scores distinct from historical P104. Five grouped fits finished, CDF saved; no actual test candidate. See P109_RESULTS.csv and P109_SEGMENTS.csv. Historical selection reuse prevents independent confirmation.
