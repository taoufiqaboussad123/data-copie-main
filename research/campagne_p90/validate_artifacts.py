import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent
oof = pd.read_csv(out / "supervised_metric_oof.csv")
train = pd.read_csv(root / "data/train.csv")
folds = pd.read_csv(out / "supervised_metric_fold_results.csv")
experiments = pd.read_csv(out / "EXPERIMENT_RESULTS.csv")
segments = pd.read_csv(out / "SEGMENT_RESULTS.csv")
summary = pd.read_csv(out / "supervised_metric_summary.csv")
manifest = json.loads((out / "ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))["sha256"]

assert len(oof) == len(train) == 5000
assert oof.id.tolist() == train.id.tolist()
assert np.allclose(oof.y, train.discount)
assert oof[["T4", "pred_metric_A", "pred_metric_B"]].notna().all().all()
assert len(folds) == 10 and (folds.groupby("model").gain_T4_minus_candidate.max() < 0).all()
assert len(experiments.loc[experiments.experiment.eq("supervised_diagonal_metric")]) == 12
assert len(segments.loc[segments.model.isin(["metric_A", "metric_B"]) & segments.fold.eq("OOF")]) == 14
bad = [name for name, digest in manifest.items() if hashlib.sha256((out / name).read_bytes()).hexdigest() != digest]
assert not bad, f"manifest mismatch: {bad}"
print(f"PASS: OOF IDs/targets aligned ({len(oof)} rows), 10 outer-fold runs, all metric candidates lose each fold.")
print(f"PASS: 12 experiment rows, 14 metric segment rows, {len(manifest)} artifact hashes valid.")
print(summary.to_string(index=False))
