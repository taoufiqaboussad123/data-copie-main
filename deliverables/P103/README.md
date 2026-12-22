# P103 checkpoint
Extract at the existing research workspace root (preserve p103_work/ and deliverables/P103/).
This is an incremental package, not a standalone repository. It depends on prior P92–P102 scripts, historical OOF archives, original training/test files and caches, including P101 anchorcal reference arrays and P100 pressure features.
All P103 scripts, completed fold prediction CSVs, raw expert CDF caches, all-market graph and manifold features, trial logs, OOF decisions, and both test candidates are included. The bulky per-fold graph feature caches can be rebuilt by rerunning market_graph.py after moving old graph_<seed>_<fold>.csv files out of the way. No raw official train/test datasets in this archive. No automatic submission.

Reproduction with same dependencies as prior workspace:
1. python p103_work/honest_risk_forest.py (see script options)
2. python p103_work/market_graph.py
3. python p103_work/market_manifold.py
4. python p103_work/graph_varying.py
5. python p103_work/graph_varying_inductive.py
6. python p103_work/nested_router.py
7. python p103_work/evaluate.py
8. python p103_work/replay.py
Scripts normally reuse cached historical features and some skip finished folds. Replay uses previously generated P100/P102 PLUS and historical test caches. Existing OOF data and candidate CSVs can be inspected without reruns.
See P103_REPORT.md for caveats, results, and next research direction.
