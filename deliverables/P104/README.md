# P104 incremental package
Extract alongside P92–P103 workspace, preserving p104_work/ and deliverables/P104/. Requires official train/test/sample submission CSVs, prior P92–P103 modules, fold/archive caches including P103 graph features and reference proxy arrays. No raw official CSVs in this archive. Cached supervised net comparables and approximate aligned reference arrays included.
Execution (same Python environment as historical workspace):
- python p104_work/masked_transport.py
- python p104_work/net_graph.py
- python p104_work/field_factor.py
- python p104_work/anchor_align.py
- python p104_work/trim_text.py
- python p104_work/spatial_tv.py
- python p104_work/risk_gate.py
- python p104_work/evaluate.py
- python p104_work/replay_guard.py
- python p104_work/finish.py
Existing fold outputs can be read without rerunning models. All results compare on reused historical folds, not a fresh validation. No Kaggle submission action in any P104 script. The P104 guard candidate is a carry-over ablation and the selected files include the two new risk routes. Aggressive alternatives are scored on OOF only.
