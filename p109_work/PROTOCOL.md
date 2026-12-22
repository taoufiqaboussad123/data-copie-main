# P109 narrow route extension (after P108 pilot)
P108 global stop criterion failed; no general extension. A new exploratory route was identified after seeing pilot segment diagnostics, based on the two previously identified difficult populations in P108 checkpoint. FIXED now, before fitting or seeing P108 CRPS scores on folds 2,4,5:
- old known km (2019-reg_year >=12 and km not missing), OR negotiable and km missing: equal-weight CDF pool of P108 boost_crps with P106 pool.
- else P106 pool unchanged.
- no more tuning of masks, hyperparameters or weights. No CE or other model sweeps.
- pilot fold gains: 1 .02587676117, 3 .03800113346; weighted .03062. Selected on pilot after global result; not preregistered P108 selection.
- extend to folds 2,4,5. Assess these three individually and pooled; require >=.03 weighted gain, >=2/3 positive; combined five require >=.03, >=4/5 positive and seller cluster CI positive to justify testing historical P104. Even this is exploratory, train folds overlap and historical outcomes already reused.
- standalone P108 CRPS trained only on outer train and original P106 grouped control are aligned; no test. P104 scores cannot be compared with P106 grouped.
