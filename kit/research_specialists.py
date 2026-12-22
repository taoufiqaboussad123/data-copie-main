"""Test segment-specific HGB experts with leakage-safe outer CV."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

from kit.data import DATA, ROOT, TARGET
from kit.research_features import add_features, add_relative_price, HGB_PARAMS


def matrices(a, b):
    cat = list(a.select_dtypes(include=["object", "string", "category"]).columns)
    num = [c for c in a.columns if c not in cat]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cat),
    ], sparse_threshold=0)
    return prep.fit_transform(a), prep.transform(b)


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    output = []
    for seed in [42, 2025]:
        folds = list(KFold(5, shuffle=True, random_state=seed).split(train))
        global_oof = np.full(len(train), np.nan)
        expert_oof = {"by_firm": np.full(len(train), np.nan),
                      "by_seller": np.full(len(train), np.nan),
                      "by_both": np.full(len(train), np.nan)}
        starts = time.perf_counter()
        for fold, (itr, iva) in enumerate(folds, 1):
            fit, val = train.iloc[itr], train.iloc[iva]
            xa = add_features(fit, ("age_price",))
            xb = add_features(val, ("age_price",))
            xa, xb = add_relative_price(fit, val, xa, xb)
            aa, bb = matrices(xa, xb)
            cfg = dict(HGB_PARAMS); cfg["random_state"] = seed
            global_model = HistGradientBoostingRegressor(**cfg).fit(aa, y[itr])
            global_oof[iva] = np.maximum(0, global_model.predict(bb))
            # Fixed, predeclared partitions. Fit expert only on segment rows from outer-train.
            masks = {
                "by_firm": [fit.price_firm.to_numpy() == g for g in [0, 1]],
                "by_seller": [fit.seller_type.to_numpy() == g for g in ["private", "dealer"]],
                "by_both": [((fit.price_firm.to_numpy() == f) & (fit.seller_type.to_numpy() == s))
                             for s in ["private", "dealer"] for f in [0, 1]],
            }
            val_masks = {
                "by_firm": [val.price_firm.to_numpy() == g for g in [0, 1]],
                "by_seller": [val.seller_type.to_numpy() == g for g in ["private", "dealer"]],
                "by_both": [((val.price_firm.to_numpy() == f) & (val.seller_type.to_numpy() == s))
                            for s in ["private", "dealer"] for f in [0, 1]],
            }
            for label in expert_oof:
                preds = np.full(len(iva), np.nan)
                for fit_mask, val_mask in zip(masks[label], val_masks[label]):
                    if not val_mask.any():
                        continue
                    if fit_mask.sum() < 100:
                        preds[val_mask] = global_oof[iva][val_mask]
                        continue
                    local = dict(cfg)
                    # More regularization for the smaller expert partitions.
                    local["min_samples_leaf"] = 35 if fit_mask.sum() < 800 else 25
                    specialist = HistGradientBoostingRegressor(**local).fit(aa[fit_mask], y[itr][fit_mask])
                    preds[val_mask] = np.maximum(0, specialist.predict(bb[val_mask]))
                expert_oof[label][iva] = preds
            print(f"seed={seed} fold={fold} done", flush=True)
        rows = []
        for name, pred in [("global HGB + age/usage", global_oof), *expert_oof.items()]:
            fmae = [mean_absolute_error(y[v], pred[v]) for _, v in folds]
            rows.append({"model": name, "mae": float(mean_absolute_error(y, pred)),
                         "fold_mae": np.round(fmae, 4).tolist(), "fold_std": float(np.std(fmae, ddof=1))})
        blend_rows = []
        for label, pred in expert_oof.items():
            for weight in [0.25, 0.5, 0.75]:
                mix = (1 - weight) * global_oof + weight * pred
                fold_mae = [mean_absolute_error(y[v], mix[v]) for _, v in folds]
                blend_rows.append({"expert": label, "weight": weight, "mae": float(mean_absolute_error(y, mix)),
                                   "fold_mae": np.round(fold_mae, 4).tolist(),
                                   "fold_std": float(np.std(fold_mae, ddof=1))})
        # Diagnostic OOF subgroup errors for global and segmented predictions.
        subgroups = []
        for col in ["price_firm", "seller_type"]:
            for value in sorted(train[col].dropna().unique()):
                mask = train[col].to_numpy() == value
                subgroups.append({"group": f"{col}={value}", "n": int(mask.sum()),
                                  "global_mae": float(mean_absolute_error(y[mask], global_oof[mask])),
                                  "firm_expert_mae": float(mean_absolute_error(y[mask], expert_oof["by_firm"][mask])),
                                  "seller_expert_mae": float(mean_absolute_error(y[mask], expert_oof["by_seller"][mask])),
                                  "both_expert_mae": float(mean_absolute_error(y[mask], expert_oof["by_both"][mask]))})
        output.append({"seed": seed, "results": rows, "blends": sorted(blend_rows, key=lambda x: x["mae"]),
                       "subgroups": subgroups, "seconds": round(time.perf_counter() - starts, 2)})
        print(json.dumps(output[-1], indent=2), flush=True)
        (ROOT / "models" / "specialist_research_results_20261212.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Saved models/specialist_research_results_20261212.json")


if __name__ == "__main__":
    main()
