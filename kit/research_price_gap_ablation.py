"""Ablate OOF expected-price and over/undervaluation features."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from kit.data import DATA, ROOT, TARGET
from kit.research_four_hypotheses import (
    SEED_PROTOCOLS, splits_for, crossfit_expected_price, fit_hgb_from_frames,
)
from kit.research_features import add_features, add_relative_price


def main():
    train = pd.read_csv(DATA / "train.csv")
    y = train[TARGET].to_numpy(dtype=float)
    prior_results = json.loads((ROOT / "models" / "four_hypotheses_results_20261213.json").read_text(encoding="utf-8"))
    baselines = {row["protocol"]: row["baseline_price_firm_segmented"]["mae"] for row in prior_results}
    all_results = []
    for protocol, seed, grouped in SEED_PROTOCOLS:
        splits = splits_for(train, seed, grouped)
        names = ["expected_price_only", "market_gap_only", "over_under_parts", "expected_plus_gap_ratio"]
        preds = {name: np.full(len(train), np.nan) for name in names}
        aux_maes = []
        for fold, (itr, iva) in enumerate(splits, 1):
            fit, val = train.iloc[itr], train.iloc[iva]
            pfit, pval = crossfit_expected_price(fit, val, seed + fold * 100, grouped)
            xfit = add_features(fit, ("age_price",)); xval = add_features(val, ("age_price",))
            xfit, xval = add_relative_price(fit, val, xfit, xval)
            log_fit = np.log1p(fit.price_mad.to_numpy(dtype=float))
            log_val = np.log1p(val.price_mad.to_numpy(dtype=float))
            gap_fit, gap_val = log_fit - pfit, log_val - pval
            variants = {
                "expected_price_only": [("expected_log_price_oof", pfit, pval)],
                "market_gap_only": [("market_log_price_gap_oof", gap_fit, gap_val)],
                "over_under_parts": [("overvaluation_log_gap", np.maximum(gap_fit, 0), np.maximum(gap_val, 0)),
                                     ("undervaluation_log_gap", np.maximum(-gap_fit, 0), np.maximum(-gap_val, 0))],
                "expected_plus_gap_ratio": [("expected_log_price_oof", pfit, pval),
                                            ("market_log_price_gap_oof", gap_fit, gap_val),
                                            ("market_price_ratio_oof", np.exp(np.clip(gap_fit, -4, 4)),
                                             np.exp(np.clip(gap_val, -4, 4)))],
            }
            for name, cols in variants.items():
                a, b = xfit.copy(), xval.copy()
                for col, xa, xb in cols:
                    a[col] = xa; b[col] = xb
                preds[name][iva] = fit_hgb_from_frames(a, b, y[itr], seed)
            aux_maes.append(mean_absolute_error(log_val, pval))
            print(f"{protocol}: ablation fold {fold}/5 complete", flush=True)
        rows=[]
        for name, pred in preds.items():
            fold_mae=[mean_absolute_error(y[v],pred[v]) for _,v in splits]
            rows.append({"variant":name,"mae":float(mean_absolute_error(y,pred)),
                         "fold_mae":np.round(fold_mae,4).tolist(),
                         "fold_std":float(np.std(fold_mae,ddof=1))})
        result={"protocol":protocol,"baseline_mae":baselines[protocol],
                "aux_log_price_mae_mean":float(np.mean(aux_maes)),"variants":rows}
        all_results.append(result)
        print(json.dumps(result,indent=2),flush=True)
        out=ROOT/"models"/"price_gap_ablation_20261213.json"
        out.write_text(json.dumps(all_results,indent=2),encoding="utf-8")
    print("Saved models/price_gap_ablation_20261213.json")


if __name__=="__main__":
    main()
