"""Descriptive train/test missingness analysis; no model fitting."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kit.data import DATA, ROOT, TARGET


def main():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y = train[TARGET]
    flex_mask = train.price_firm.eq(0)
    features = [c for c in train.columns if c not in ["id", TARGET]]
    rows = []
    miss_train = train[features].isna()
    miss_test = pd.DataFrame({c: (test[c].isna() if c in test else np.ones(len(test), dtype=bool)) for c in features})
    for c in features:
        mt, ms = miss_train[c], miss_test[c]
        row = {"feature": c, "train_missing_rate": float(mt.mean()),
               "test_missing_rate_or_absent": float(ms.mean()), "train_test_rate_delta": float(ms.mean()-mt.mean()),
               "column_absent_from_test": c not in test.columns}
        if mt.any():
            missing = flex_mask & mt
            present = flex_mask & ~mt
            row.update({"flexible_missing_n": int(missing.sum()),
                        "flexible_missing_rate": float(mt[flex_mask].mean()),
                        "discount_median_when_missing": float(y[missing].median()) if missing.any() else None,
                        "discount_median_when_present": float(y[present].median()) if present.any() else None,
                        "median_discount_difference": float(y[missing].median()-y[present].median()) if missing.any() and present.any() else None,
                        "zero_discount_rate_when_missing": float(y[missing].eq(0).mean()) if missing.any() else None,
                        "zero_discount_rate_when_present": float(y[present].eq(0).mean()) if present.any() else None,
                        "missing_rate_price_firm_0": float(mt[train.price_firm.eq(0)].mean()),
                        "missing_rate_price_firm_1": float(mt[train.price_firm.eq(1)].mean())})
        else:
            row.update({"flexible_missing_n": 0, "flexible_missing_rate": 0.0})
        rows.append(row)

    # Co-occurrence is evaluated only on records where both fields exist in train.
    flags = miss_train[features]
    pairs = []
    for i, a in enumerate(features):
        if flags[a].sum() == 0: continue
        for b in features[i+1:]:
            if flags[b].sum() == 0: continue
            union = int((flags[a] | flags[b]).sum())
            both = int((flags[a] & flags[b]).sum())
            if both:
                pairs.append({"feature_a": a, "feature_b": b, "n_both_missing": both,
                              "jaccard": both / union,
                              "lift_vs_independence": float((both / len(train)) /
                                  max(1e-12, flags[a].mean() * flags[b].mean()))})
    pairs.sort(key=lambda r: (r["lift_vs_independence"], r["n_both_missing"]), reverse=True)

    flex = train.loc[flex_mask].copy()
    fmiss = miss_train.loc[flex_mask].loc[:, features]
    fmiss["missing_count"] = fmiss.sum(axis=1)
    missing_count = flex.assign(missing_count=fmiss.missing_count.to_numpy()).groupby("missing_count").agg(
        n=(TARGET,"size"), median_discount=(TARGET,"median"), mean_discount=(TARGET,"mean"),
        zero_rate=(TARGET,lambda s: float(s.eq(0).mean()))).reset_index().to_dict("records")
    results = {"n_train": len(train), "n_test": len(test), "target_missing_test_by_design": "discount" not in test.columns,
               "missingness_by_feature": rows, "top_missingness_cooccurrences": pairs[:20],
               "discount_by_number_of_missing_predictors_flexible_ads": missing_count,
               "interpretation_note": "Associations describe this sample and are not causal. n_messages is deliberately excluded from predictors because it is absent from test; its train/test missingness is shown.",
               "target_missingness_metrics": {"n_messages_train_missing_rate": float(train.n_messages.isna().mean()),
                                               "n_messages_test_missing_or_absent_rate": 1.0}}
    path = ROOT / "models" / "missingness_patterns_20261213.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {path}; {len(rows)} fields profiled, top {min(20,len(pairs))} co-missing pairs retained.")
    print(json.dumps({"km": next(x for x in rows if x["feature"] == "km"),
                      "messages": next(x for x in rows if x["feature"] == "n_messages"),
                      "missing_count": missing_count, "top_pairs": pairs[:8]}, indent=2))


if __name__ == "__main__":
    main()
