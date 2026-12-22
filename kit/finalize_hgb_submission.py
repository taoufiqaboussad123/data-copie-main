"""Fit the validated HGB model and write a fresh, checked Kaggle CSV.

This script uses only the competition train/test CSVs. It does not call Kaggle.
Run from the repository root with the project Python environment:
    uv run python -m kit.finalize_hgb_submission
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import OneHotEncoder

from kit.data import DATA, ROOT, SUBMISSIONS, TARGET, N_TEST

SEED = 42
PARAMS = {
    "loss": "quantile",
    "quantile": 0.5,
    "max_iter": 300,
    "max_leaf_nodes": 15,
    "learning_rate": 0.08,
    "l2_regularization": 3.0,
    "min_samples_leaf": 25,
    "early_stopping": False,
    "random_state": SEED,
}
VALIDATION = {
    "protocol": "5-fold shuffled KFold, fixed seeds 42 and 2025",
    "seed_42_mae": 3.5763040374716235,
    "seed_42_fold_mae": [3.2880, 3.6004, 3.6869, 3.7224, 3.5838],
    "seed_42_fold_sd": 0.171280,
    "seed_2025_mae": 3.5719720686216943,
    "seed_2025_fold_mae": [3.7444, 3.4116, 3.4817, 3.6811, 3.5411],
    "seed_2025_fold_sd": 0.138282,
    "blend_result": "0% LightGBM + 100% selected HGB; blend had no gain",
}


def raw_features(frame: pd.DataFrame) -> pd.DataFrame:
    # n_messages is deliberately excluded: it is entirely absent from test.
    return frame.drop(columns=["id", TARGET, "n_messages"], errors="ignore").copy()


def reference_price_features(
    fit_frame: pd.DataFrame, apply_frame: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Add train-only similar-car price references; use leave-one-out for fit rows."""
    xfit, xapply = raw_features(fit_frame), raw_features(apply_frame)
    log_price = np.log1p(fit_frame["price_mad"].clip(lower=0).to_numpy(dtype=float))
    global_mean = float(np.mean(log_price))
    stats_bundle: dict = {"global_log_price_mean": global_mean, "groups": {}}
    for columns, label in [(["make", "model"], "model"),
                           (["make", "model", "reg_year"], "model_year")]:
        fit_keys = fit_frame[columns].fillna("__NA__").astype(str).agg("|".join, axis=1)
        apply_keys = apply_frame[columns].fillna("__NA__").astype(str).agg("|".join, axis=1)
        stats = pd.DataFrame({"key": fit_keys.to_numpy(), "value": log_price}).groupby("key").value.agg(["sum", "count"])
        sums = stats["sum"].reindex(fit_keys).to_numpy(dtype=float)
        counts = stats["count"].reindex(fit_keys).to_numpy(dtype=float)
        loo = np.full(len(log_price), global_mean, dtype=float)
        repeated = counts > 1
        loo[repeated] = (sums[repeated] - log_price[repeated]) / (counts[repeated] - 1)
        means = stats["sum"] / stats["count"]
        mapped = apply_keys.map(means).fillna(global_mean).to_numpy(dtype=float)
        xfit[f"ref_logprice_{label}"] = loo
        xapply[f"ref_logprice_{label}"] = mapped
        stats_bundle["groups"][label] = means.to_dict()
    xfit["price_vs_model"] = log_price - xfit["ref_logprice_model"].to_numpy()
    test_log_price = np.log1p(apply_frame["price_mad"].clip(lower=0).to_numpy(dtype=float))
    xapply["price_vs_model"] = test_log_price - xapply["ref_logprice_model"].to_numpy()
    return xfit, xapply, stats_bundle


def make_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    categories = list(x.select_dtypes(include=["object", "string", "category"]).columns)
    numeric = [column for column in x.columns if column not in categories]
    return ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median", add_indicator=True), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), categories),
        ],
        sparse_threshold=0,
    )


def unused_path(directory: Path, stem: str, suffix: str) -> Path:
    candidate = directory / f"{stem}{suffix}"
    version = 2
    while candidate.exists():
        candidate = directory / f"{stem}_v{version}{suffix}"
        version += 1
    return candidate


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    if len(test) != N_TEST or TARGET not in train:
        raise ValueError("Unexpected challenge data shape or missing target")
    if train[TARGET].isna().any():
        raise ValueError("Training target contains missing values")
    if "n_messages" in raw_features(train).columns or "n_messages" in raw_features(test).columns:
        raise AssertionError("n_messages must not enter model features")

    xtrain, xtest, price_stats = reference_price_features(train, test)
    preprocessor = make_preprocessor(xtrain)
    train_matrix = preprocessor.fit_transform(xtrain)
    test_matrix = preprocessor.transform(xtest)
    model = HistGradientBoostingRegressor(**PARAMS)
    model.fit(train_matrix, train[TARGET].to_numpy(dtype=float))
    predictions = np.maximum(0.0, model.predict(test_matrix))
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain NaN or infinite values")

    SUBMISSIONS.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    date_tag = datetime.now().strftime("%Y%m%d")
    csv_path = unused_path(SUBMISSIONS, f"submission_hgb_relative_price_{date_tag}", ".csv")
    model_path = unused_path(ROOT / "models", f"hgb_relative_price_{date_tag}", ".joblib")
    script_path = Path(__file__)
    script_sha256 = hashlib.sha256(script_path.read_bytes()).hexdigest()

    # Keep test order exactly as provided; the checker accepts any order but this is auditable.
    submission = pd.DataFrame({"id": test["id"].to_numpy(), TARGET: predictions})
    submission.to_csv(csv_path, index=False)
    metadata = {
        "model": "HistGradientBoostingRegressor",
        "parameters": PARAMS,
        "features": list(xtrain.columns),
        "excluded": ["id", TARGET, "n_messages"],
        "validation": VALIDATION,
        "validation_baselines": {
            "HGB quantile raw reference seed42": 3.646778,
            "LightGBM MAE seed42": 3.681855,
            "selected model improvement vs HGB reference": 3.646778 - VALIDATION["seed_42_mae"],
            "selected model improvement vs LightGBM MAE": 3.681855 - VALIDATION["seed_42_mae"],
        },
        "seed": SEED,
        "libraries": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "script": str(script_path.relative_to(ROOT)),
        "script_sha256": script_sha256,
        "train_rows": len(train),
        "test_rows": len(test),
        "prediction_summary": {"mean": float(predictions.mean()), "min": float(predictions.min()), "max": float(predictions.max())},
    }
    joblib.dump({"model": model, "preprocessor": preprocessor, "price_reference_stats": price_stats, "metadata": metadata}, model_path)
    metadata_path = unused_path(ROOT / "models", f"hgb_relative_price_{date_tag}", ".json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    # Verify exact structure, IDs, original order, and values before returning paths.
    saved = pd.read_csv(csv_path)
    if list(saved.columns) != ["id", TARGET] or len(saved) != N_TEST:
        raise AssertionError("Submission structure is invalid")
    if not saved["id"].equals(test["id"]):
        raise AssertionError("Submission IDs or row order differ from test.csv")
    values = saved[TARGET].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise AssertionError("Submission predictions are missing, non-finite, or negative")
    print(f"CSV: {csv_path.relative_to(ROOT)}")
    print(f"Model: {model_path.relative_to(ROOT)}")
    print(f"Metadata: {metadata_path.relative_to(ROOT)}")
    print(f"Local CV MAE: seed42={VALIDATION['seed_42_mae']:.6f}; seed2025={VALIDATION['seed_2025_mae']:.6f}")
    print(f"Predictions: n={len(values)}, mean={values.mean():.4f}, min={values.min():.4f}, max={values.max():.4f}; ids/order/missing/finite checks passed")


if __name__ == "__main__":
    main()
