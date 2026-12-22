"""Prepare submission 5 with the frozen, P3-confirmed decote_net recipe.

Modes:
  --parity : fit only archived P3 fold 731/1 and compare to its saved OOF result.
  --fit    : allowed only after a passing parity report; fit all train rows and
             write a new model bundle, metadata file, and submission CSV.

No Kaggle upload, external data, model selection, or parameter search occurs.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kit.data import DATA, TARGET  # noqa: E402
from kit.research_features import HGB_PARAMS, add_features, add_relative_price  # noqa: E402
from kit.research_four_hypotheses import lgb_frame, price_model_features  # noqa: E402
from kit.research_missingness_local_20261213 import RESIDUAL_PARAMS  # noqa: E402
from research.campagne_01 import decote, validation  # noqa: E402
from research.campagne_01.distribution import inner_splits  # noqa: E402

FINAL_SEED = 20261213
FINAL_FOLD = 1
GROUPED = False
N_AUX_FOLDS_OUTER = 5
N_RESIDUAL_FOLDS = 3
SUBMISSION_NAME = "submission5_decote_net_20261213.csv"
MODEL_NAME = "decote_net_submission5_20261213.joblib"
META_NAME = "decote_net_submission5_20261213.json"
PARITY_NAME = "parity_731_fold1.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_frozen_sources() -> dict:
    from research.confirmation_p3.confirmer import verify
    hashes, versions = verify()
    if list(versions) != ["3.12.13", "1.9.1", "4.7.0", "3.1.1", "2.5.4"]:
        raise RuntimeError(f"P3 environment mismatch: {versions}")
    return {"source_hashes": hashes, "versions": versions}


def folds(df: pd.DataFrame, seed: int, n: int):
    return inner_splits(df, seed, GROUPED, n)


def fit_market_gap_aux(tr: pd.DataFrame, va: pd.DataFrame, seed: int):
    """Exact clone of crossfit_expected_price, retaining models for the bundle."""
    xtr, xva = price_model_features(tr), price_model_features(va)
    y = np.log1p(tr.price_mad.to_numpy(dtype=float))
    oof = np.full(len(tr), np.nan)
    val_preds, models = [], []
    split_list = folds(tr, seed + 37, N_AUX_FOLDS_OUTER)
    for j, (ia, ib) in enumerate(split_list):
        a, b, cats = lgb_frame(xtr.iloc[ia], xtr.iloc[ib])
        model = LGBMRegressor(objective="regression_l1", n_estimators=350, num_leaves=20,
                              learning_rate=0.03, min_child_samples=35, reg_lambda=5,
                              verbosity=-1, n_jobs=4, random_state=seed + j + 1)
        model.fit(a, y[ia], categorical_feature=cats)
        oof[ib] = model.predict(b)

        xv = price_model_features(va)
        cat_cols = list(xv.select_dtypes(include=["object", "string", "category"]).columns)
        for col, levels in zip(cat_cols, model.booster_.pandas_categorical):
            vals = xv[col].astype("string")
            lev = pd.Index(levels)
            xv[col] = pd.Categorical(vals.where(vals.isin(lev), pd.NA), categories=lev)
        val_preds.append(model.predict(xv))
        models.append({"model": model, "seed": seed + j + 1,
                       "training_rows": int(len(ia)), "validation_rows": int(len(ib))})
    if not np.isfinite(oof).all():
        raise RuntimeError("Expected-price OOF predictions contain missing values")
    return oof, np.mean(val_preds, axis=0), models


def outer_features(tr: pd.DataFrame, va: pd.DataFrame, seed: int):
    z, w = validation.normalized(tr, "deux"), validation.normalized(va, "deux")
    pfit, pva, market_models = fit_market_gap_aux(z, w, seed)
    x, b = add_features(z, ("age_price",)), add_features(w, ("age_price",))
    x, b = add_relative_price(z, w, x, b)
    x[validation.gap] = np.log1p(z.price_mad.to_numpy(dtype=float)) - pfit
    b[validation.gap] = np.log1p(w.price_mad.to_numpy(dtype=float)) - pva
    # Reproduce the frozen "deux" unit-normalization provenance flags.
    for feat, raw in [(x, tr), (b, va)]:
        for col in ("price_mad", "engine_l"):
            feat[col + "_original"] = raw[col].to_numpy()
            feat[col + "_format"] = (feat[col] != feat[col + "_original"]).astype(int)
    return x, b, pfit, pva, market_models


def fit_net_margin_aux(tr: pd.DataFrame, va: pd.DataFrame, seed: int, n: int):
    """Exact clone of decote.ridge(affiche=False), retaining fold models."""
    z, w = validation.normalized(tr, "deux"), validation.normalized(va, "deux")
    xdict, vdict = decote.design(tr), decote.design(va)
    px = z.price_mad.to_numpy(dtype=float)
    sale = px * (1 - tr.discount.to_numpy(dtype=float) / 100)
    target_log = np.log(sale)
    oof = np.full(len(tr), np.nan)
    test_log_predictions, estimators = [], []
    for j, (ia, ib) in enumerate(folds(z, seed, n)):
        enc = DictVectorizer()
        a = enc.fit_transform([xdict[k] for k in ia])
        hold = enc.transform([xdict[k] for k in ib] + vdict)
        model = Ridge(alpha=1.5, solver="lsqr", tol=1e-6).fit(a, target_log[ia])
        pred = model.predict(hold)
        oof[ib] = pred[:len(ib)]
        test_log_predictions.append(pred[len(ib):])
        estimators.append({"vectorizer": enc, "model": model, "seed_fold": j,
                           "training_rows": int(len(ia)), "validation_rows": int(len(ib))})
    if not np.isfinite(oof).all():
        raise RuntimeError("Net-price OOF predictions contain missing values")
    test_log = np.mean(test_log_predictions, axis=0)
    margin_train = np.log(px) - oof
    margin_test = np.log(w.price_mad.to_numpy(dtype=float)) - test_log
    return margin_train, margin_test, oof, test_log, estimators


def dense_with_transformer(a: pd.DataFrame, b: pd.DataFrame):
    cats = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    nums = [c for c in a.columns if c not in cats]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats),
    ], sparse_threshold=0)
    return prep.fit_transform(a), prep.transform(b), prep


def candidate_predict(tr: pd.DataFrame, va: pd.DataFrame, y: np.ndarray,
                      seed: int, fold: int, *, keep_artifacts=False):
    """Frozen decote_net fold recipe; return validation predictions."""
    outer_seed = seed + 100 * fold
    x, b, market_oof, market_apply, market_models = outer_features(tr, va, outer_seed)
    margin_tr, margin_va, net_oof, net_apply, net_models = fit_net_margin_aux(
        tr, va, outer_seed + 37, N_AUX_FOLDS_OUTER)
    x["marge_aux"], b["marge_aux"] = margin_tr, margin_va
    a, bv, prep = dense_with_transformer(x, b)
    mask = tr.price_firm.eq(0).to_numpy()
    hgb = HistGradientBoostingRegressor(**dict(HGB_PARAMS, random_state=seed + fold))
    hgb.fit(a[mask], y[mask])
    base = np.maximum(0, hgb.predict(bv))
    base[va.price_firm.eq(1).to_numpy()] = 0

    flex_ix = np.flatnonzero(mask)
    residual_parts = []
    # In P3 the outer slot occupies loop index 0; the residual subfolds therefore
    # start at j=1 when deriving their frozen random seeds.
    for j, (ia, ib) in enumerate(folds(tr.iloc[flex_ix], seed + 707 + fold, N_RESIDUAL_FOLDS), start=1):
        tri, hoi = flex_ix[ia], flex_ix[ib]
        train_inner, hold_inner = tr.iloc[tri], tr.iloc[hoi]
        rs = seed + 10000 * fold + j - 1
        xi, bi = validation.features(train_inner, hold_inner, "deux", rs, GROUPED, True)
        xi["marge_aux"], bi["marge_aux"], _ = decote.ridge(
            train_inner, hold_inner, rs + 37, GROUPED, N_RESIDUAL_FOLDS, affiche=False)
        ai, bh = validation.prep_dense(xi, bi)
        hgb_inner = HistGradientBoostingRegressor(
            **dict(HGB_PARAMS, random_state=seed + fold * 1000 + j - 1))
        hgb_inner.fit(ai, y[tri])
        meta = bi[validation.cols].copy()
        meta["base_oof_prediction"] = np.maximum(0, hgb_inner.predict(bh))
        meta.index = hoi
        residual_parts.append(meta)

    meta = pd.concat(residual_parts).sort_index()
    if not np.array_equal(meta.index.to_numpy(), flex_ix):
        raise RuntimeError("Residual OOF rows do not cover flexible-price training rows exactly once")
    residual_y = y[flex_ix] - meta.base_oof_prediction.to_numpy(dtype=float)
    residual_model = HistGradientBoostingRegressor(
        **RESIDUAL_PARAMS, random_state=seed + fold).fit(meta, residual_y)
    corrected = base.copy()
    vflex = va.price_firm.eq(0).to_numpy()
    val_meta = b[validation.cols].copy()
    val_meta["base_oof_prediction"] = base
    corrected[vflex] = np.maximum(0, base[vflex] + residual_model.predict(val_meta.loc[vflex]))

    if not keep_artifacts:
        return corrected
    return corrected, {
        "market_price_models": market_models,
        "market_log_price_oof_train": market_oof,
        "market_log_price_predictions_test": market_apply,
        "net_price_ridge_models": net_models,
        "net_price_log_oof_train": net_oof,
        "net_price_log_predictions_test": net_apply,
        "margin_aux_train": margin_tr,
        "margin_aux_test": margin_va,
        "base_preprocessor": prep,
        "base_model": hgb,
        "base_feature_columns": list(x.columns),
        "base_training_mask_flexible": mask,
        "base_oof_meta_rows": meta,
        "residual_targets": residual_y,
        "residual_model": residual_model,
        "residual_feature_columns": list(meta.columns),
        "test_base_predictions": base,
        "test_predictions": corrected,
    }


def parity_check() -> dict:
    audit = verify_frozen_sources()
    train = pd.read_csv(DATA / "train.csv")
    seed = 731
    from research.confirmation_p3.confirmer import splits as p3_splits
    splits = p3_splits(seed)
    ix, va_ix = splits[0]
    expected_path = ROOT / "research" / "confirmation_p3" / "oof_731_1.npz"
    if not expected_path.exists():
        raise FileNotFoundError(expected_path)
    actual = candidate_predict(train.iloc[ix], train.iloc[va_ix], train.discount.to_numpy(dtype=float)[ix],
                              seed, 1)
    with np.load(expected_path) as saved:
        if not np.array_equal(saved["idx"], va_ix):
            raise RuntimeError("Archived P3 fold indices do not match current source split")
        expected = saved["decote_net"]
    delta = np.abs(actual - expected)
    report = {"candidate": "decote_net", "parity": "PASS" if delta.max() <= 1e-10 else "FAIL",
              "seed": seed, "fold": 1, "n_rows": int(len(va_ix)),
              "max_absolute_prediction_difference": float(delta.max()),
              "mean_absolute_prediction_difference": float(delta.mean()),
              "train_sha256": sha256(DATA / "train.csv"),
              "archived_p3_oof_sha256": sha256(expected_path),
              "source_hashes_verified": audit["source_hashes"],
              "versions": audit["versions"]}
    if report["parity"] != "PASS":
        raise RuntimeError(f"P3 parity failed: max delta {delta.max()}")
    return report


def do_parity():
    out = ROOT / "research" / "submission5" / PARITY_NAME
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    report = parity_check()
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def do_fit():
    out_dir = ROOT / "research" / "submission5"
    parity_path = out_dir / PARITY_NAME
    plan_path = out_dir / "fit_plan.json"
    if not plan_path.exists():
        raise RuntimeError("A pre-recorded, frozen fit plan is required before training")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("final_seed") != FINAL_SEED or plan.get("candidate") != "decote_net":
        raise RuntimeError("Fit plan does not match the frozen candidate and final seed")
    if not parity_path.exists() or json.loads(parity_path.read_text(encoding="utf-8"))["parity"] != "PASS":
        raise RuntimeError("A passing archived-fold parity check is required before the full fit")
    submission_path = ROOT / "submissions" / SUBMISSION_NAME
    model_path = ROOT / "models" / MODEL_NAME
    meta_path = ROOT / "models" / META_NAME
    for p in (submission_path, model_path, meta_path):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {p}")
    audit = verify_frozen_sources()
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    if len(train) != 5000 or len(test) != 3000:
        raise RuntimeError(f"Unexpected official data shapes: train={train.shape}, test={test.shape}")
    train_hash, test_hash = sha256(DATA / "train.csv"), sha256(DATA / "test.csv")
    y = train.discount.to_numpy(dtype=float)
    started = time.perf_counter()
    pred, artifacts = candidate_predict(train, test, y, FINAL_SEED, FINAL_FOLD, keep_artifacts=True)
    if not np.isfinite(pred).all() or (pred < 0).any() or (pred > 100).any():
        raise RuntimeError("Model predictions must be finite and between 0 and 100")
    fixed = test.price_firm.eq(1).to_numpy()
    if not np.all(pred[fixed] == 0):
        raise RuntimeError("Frozen-price ads must receive exactly zero")
    sub = pd.DataFrame({"id": test.id.to_numpy(), TARGET: pred})
    if list(sub.columns) != ["id", "discount"] or len(sub) != 3000:
        raise RuntimeError("Unexpected submission schema")
    if sub.id.isna().any() or sub.id.duplicated().any() or not np.array_equal(sub.id.to_numpy(), test.id.to_numpy()):
        raise RuntimeError("Submission IDs are missing, duplicated, or not in test order")

    # Save candidate and submission only to fresh, unique paths.
    joblib.dump({"candidate": "decote_net", "final_seed": FINAL_SEED,
                 "final_fold_seed_convention": FINAL_FOLD, "grouped": GROUPED,
                 "train_sha256": train_hash, "test_sha256": test_hash,
                 "artifacts": artifacts}, model_path, compress=3)
    sub.to_csv(submission_path, index=False, float_format="%.12g")
    elapsed = time.perf_counter() - started
    metadata = {
        "candidate": "decote_net", "source": "P3 confirmation archive; exact selected branch",
        "kaggle_score_before_submission": 3.31446,
        "local_exploratory_mae": 3.18923, "local_confirmed_mae": 3.20607,
        "new_full_train_cv_score_claimed": None,
        "final_seed": FINAL_SEED, "final_fold_seed_convention": FINAL_FOLD,
        "grouped": GROUPED, "outer_expected_price_folds": N_AUX_FOLDS_OUTER,
        "residual_folds": N_RESIDUAL_FOLDS,
        "target_predictors_excluded": ["id", "discount", "n_messages"],
        "hgb_params": dict(HGB_PARAMS, random_state=FINAL_SEED + FINAL_FOLD),
        "residual_params": dict(RESIDUAL_PARAMS, random_state=FINAL_SEED + FINAL_FOLD),
        "net_price_ridge_params": {"alpha": 1.5, "solver": "lsqr", "tol": 1e-6,
                                   "target": "log(price_mad * (1 - discount/100))",
                                   "sample_weight": None},
        "net_price_model": {"type": "fold-wise Ridge via DictVectorizer", "folds": 5,
                            "average": "arithmetic mean of fold log-price estimates"},
        "market_price_model": {"type": "LGBMRegressor", "objective": "regression_l1",
                               "n_estimators": 350, "num_leaves": 20, "learning_rate": .03,
                               "min_child_samples": 35, "reg_lambda": 5, "n_jobs": 4},
        "data": {"train_sha256": train_hash, "test_sha256": test_hash,
                 "train_rows": len(train), "test_rows": len(test)},
        "parity_report": str(parity_path.relative_to(ROOT)).replace("\\", "/"),
        "parity_max_abs_diff": json.loads(parity_path.read_text(encoding="utf-8"))["max_absolute_prediction_difference"],
        "parity_report_sha256": sha256(parity_path),
        "fit_plan_sha256": sha256(plan_path),
        "finalizer_script": str(Path(__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
        "finalizer_script_sha256": sha256(Path(__file__).resolve()),
        "submission": str(submission_path.relative_to(ROOT)).replace("\\", "/"),
        "submission_sha256": sha256(submission_path),
        "model_bundle": str(model_path.relative_to(ROOT)).replace("\\", "/"),
        "model_bundle_sha256": sha256(model_path),
        "preparation_seconds": round(elapsed, 2),
        "external_data_or_pretrained_models": False,
        "kaggle_upload_performed": False,
        "source_sha256": audit["source_hashes"], "versions": audit["versions"],
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("--parity", "--fit"):
        raise SystemExit("Usage: python -B -m research.submission5.prepare_decote_net_submission5 --parity|--fit")
    if sys.argv[1] == "--parity":
        do_parity()
    else:
        do_fit()
