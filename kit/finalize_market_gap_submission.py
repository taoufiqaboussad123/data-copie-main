"""Fit the validated price_firm + OOF market-gap candidate and write a fresh CSV.

No external data or Kaggle API is used by this module. It only prepares artifacts;
submission remains a separate, explicit action through kit.submit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from kit.data import DATA, ROOT, SUBMISSIONS, TARGET, N_TEST
from kit.research_features import add_features, add_relative_price, HGB_PARAMS
from kit.research_four_hypotheses import price_model_features

SEED = 42
PRICE_MODEL_PARAMS = {
    "objective": "regression_l1", "n_estimators": 350, "num_leaves": 20,
    "learning_rate": 0.03, "min_child_samples": 35, "reg_lambda": 5,
    "verbosity": -1, "n_jobs": 4,
}
PRIMARY_PARAMS = dict(HGB_PARAMS)
PRIMARY_PARAMS["random_state"] = SEED
CV_RESULTS = {
    "baseline_segmented": {"KFold_42": 3.4389094995, "KFold_2025": 3.4494883316, "GroupKFold_seller": 3.4457176711},
    "price_gap_only": {"KFold_42": 3.3195622666, "KFold_2025": 3.3401656956, "GroupKFold_seller": 3.3293187062},
    "price_firm_rule": "price_firm=1 => 0; fit HGB quantile on price_firm=0 rows",
}


def unique_path(folder: Path, stem: str, suffix: str) -> Path:
    path = folder / f"{stem}{suffix}"
    i = 2
    while path.exists():
        path = folder / f"{stem}_v{i}{suffix}"
        i += 1
    return path


def fit_price_model(fit: pd.DataFrame, apply: pd.DataFrame, seed: int):
    xa, xb = price_model_features(fit), price_model_features(apply)
    cats = list(xa.select_dtypes(include=["object", "string", "category"]).columns)
    levels = {}
    for col in cats:
        lev = pd.Index(xa[col].dropna().astype(str).unique())
        levels[col] = lev
        xa[col] = pd.Categorical(xa[col].astype("string"), categories=lev)
        vals = xb[col].astype("string")
        xb[col] = pd.Categorical(vals.where(vals.isin(lev), pd.NA), categories=lev)
    params = dict(PRICE_MODEL_PARAMS); params["random_state"] = seed
    model = LGBMRegressor(**params)
    model.fit(xa, np.log1p(fit.price_mad.to_numpy(dtype=float)), categorical_feature=cats)
    return np.asarray(model.predict(xb), dtype=float), model, {k: list(v) for k, v in levels.items()}


def crossfit_price_full(train: pd.DataFrame, test: pd.DataFrame):
    from sklearn.model_selection import KFold
    folds = list(KFold(5, shuffle=True, random_state=SEED + 37).split(train))
    train_log_price_oof = np.full(len(train), np.nan, dtype=float)
    test_price_predictions = []
    models = []
    category_levels = []
    for fold, (itr, iva) in enumerate(folds, 1):
        pfit, model, levels = fit_price_model(train.iloc[itr], train.iloc[iva], SEED + fold)
        train_log_price_oof[iva] = pfit
        ptest, _, _ = fit_price_model(train.iloc[itr], test, SEED + fold)
        test_price_predictions.append(ptest)
        models.append(model)
        category_levels.append(levels)
    if not np.isfinite(train_log_price_oof).all():
        raise AssertionError("OOF expected-price feature has missing rows")
    return train_log_price_oof, np.mean(test_price_predictions, axis=0), models, category_levels


def main():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    if len(test) != N_TEST or train[TARGET].isna().any():
        raise ValueError("Unexpected challenge data size or missing target")
    if "n_messages" in test and not test.n_messages.isna().all():
        raise ValueError("This pipeline assumes test n_messages is unavailable")

    pred_log_price_fit, pred_log_price_test, price_models, price_levels = crossfit_price_full(train, test)
    xfit = add_features(train, ("age_price",))
    xtest = add_features(test, ("age_price",))
    xfit, xtest = add_relative_price(train, test, xfit, xtest)
    log_price_fit = np.log1p(train.price_mad.to_numpy(dtype=float))
    log_price_test = np.log1p(test.price_mad.to_numpy(dtype=float))
    xfit["market_log_price_gap_oof"] = log_price_fit - pred_log_price_fit
    xtest["market_log_price_gap_oof"] = log_price_test - pred_log_price_test

    categories = list(xfit.select_dtypes(include=["object", "string", "category"]).columns)
    numeric = [c for c in xfit.columns if c not in categories]
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), categories),
    ], sparse_threshold=0)
    xtrain_matrix = preprocessor.fit_transform(xfit)
    xtest_matrix = preprocessor.transform(xtest)

    negotiable = train.price_firm.to_numpy() == 0
    primary = HistGradientBoostingRegressor(**PRIMARY_PARAMS)
    primary.fit(xtrain_matrix[negotiable], train.loc[negotiable, TARGET].to_numpy(dtype=float))
    predictions = np.zeros(len(test), dtype=float)
    test_negotiable = test.price_firm.to_numpy() == 0
    predictions[test_negotiable] = np.maximum(0, primary.predict(xtest_matrix[test_negotiable]))

    SUBMISSIONS.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    date_tag = "20261213"
    csv_path = unique_path(SUBMISSIONS, f"submission_segmented_market_gap_{date_tag}", ".csv")
    model_path = unique_path(ROOT / "models", f"segmented_market_gap_{date_tag}", ".joblib")
    metadata_path = unique_path(ROOT / "models", f"segmented_market_gap_{date_tag}", ".json")
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metadata = {
        "model": "price_firm segmented HistGradientBoostingRegressor with cross-fitted expected-price gap",
        "seed": SEED,
        "primary_parameters": PRIMARY_PARAMS,
        "price_model_parameters": PRICE_MODEL_PARAMS,
        "features": list(xfit.columns),
        "excluded_predictors": ["id", TARGET, "n_messages", "price_mad (excluded from auxiliary price model inputs only)"],
        "price_gap_definition": "log1p(actual price_mad) - inner_oof predicted log1p(price_mad)",
        "auxiliary_train_oof_protocol": "5-fold KFold shuffled; random_state=79; fit price model on 80% folds; predict held-out rows",
        "auxiliary_test_protocol": "average five auxiliary price models, each trained on 80% of train",
        "validation": CV_RESULTS,
        "libraries": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "lightgbm": lightgbm.__version__},
        "script": str(Path(__file__).relative_to(ROOT)),
        "script_sha256": script_sha,
        "train_rows": len(train), "test_rows": len(test),
        "train_price_firm_0_rows": int(negotiable.sum()),
        "prediction_summary": {"mean": float(predictions.mean()), "min": float(predictions.min()), "max": float(predictions.max())},
    }
    joblib.dump({"primary_model": primary, "primary_preprocessor": preprocessor,
                 "auxiliary_price_models": price_models, "auxiliary_category_levels": price_levels,
                 "metadata": metadata}, model_path)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    sub = pd.DataFrame({"id": test.id.to_numpy(), TARGET: predictions})
    sub.to_csv(csv_path, index=False)

    saved = pd.read_csv(csv_path)
    if list(saved.columns) != ["id", TARGET] or len(saved) != N_TEST:
        raise AssertionError("Invalid submission columns or row count")
    if not saved.id.equals(test.id):
        raise AssertionError("Submission IDs or order differ from test.csv")
    vals = saved[TARGET].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals < 0).any():
        raise AssertionError("Submission contains missing, infinite or negative predictions")
    print(f"CSV: {csv_path.relative_to(ROOT)}")
    print(f"Model: {model_path.relative_to(ROOT)}")
    print(f"Metadata: {metadata_path.relative_to(ROOT)}")
    print(f"Rows={len(saved)}; mean={vals.mean():.4f}; min={vals.min():.4f}; max={vals.max():.4f}; order/IDs/values OK")


if __name__ == "__main__":
    main()
