"""Append the executed 13 Dec advanced research results to the research notebook."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
notebook_path = root / "notebooks" / "mae_model_improvement.ipynb"
advanced = json.loads((root / "models" / "advanced_candidate_results_20261213.json").read_text(encoding="utf-8"))
residual = json.loads((root / "models" / "oof_residual_correction_results_20261213.json").read_text(encoding="utf-8"))
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
heading = "## Advanced follow-up - 13 December 2026"
if any(heading in "".join(cell.get("source", [])) for cell in notebook["cells"]):
    raise SystemExit("Advanced results are already appended; refusing to duplicate the notebook section.")

by_protocol = {r["protocol"]: r for r in advanced}
res_by_protocol = {r["protocol"]: r for r in residual}
protocols = ["KFold_42", "KFold_2025", "GroupKFold_seller"]
rows = []
for p in protocols:
    r = by_protocol[p]
    scores = {m["model"]: m["oof_mae"] for m in r["models"]}
    base = scores["hgb_gap"]
    inter = scores["hgb_gap_interactions"]
    blend = r["fixed_seed42_selected_blend_confirmation"] if p == protocols[-1] else None
    if p == protocols[0]:
        blend_score = r["blend_grid_best_for_this_protocol"]["mae"]
    else:
        # The seed-42-selected 50/50 weight was evaluated unchanged on both confirmations.
        blend_score = next(x["mae"] for x in by_protocol[protocols[-1]]["fixed_seed42_selected_blend_confirmation"] if x["protocol"] == p)
    rr = res_by_protocol[p]["models"]
    rows.append((p, base, inter, blend_score, rr["base_plus_oof_median"]["mae"], rr["base_plus_oof_hgb"]["mae"]))

table = "| Validation | HGB gap baseline | Gap interactions | 50/50 blend (weight picked on KFold 42) | OOF median correction | OOF nonlinear residual correction |\n|---|---:|---:|---:|---:|---:|\n"
table += "\n".join("| %s | %.4f | %.4f | %.4f | %.4f | %.4f |" % row for row in rows)
section = f"""{heading}

No external datasets or credentials were used. No Kaggle submission was made. The fourth submitted model is archived byte-for-byte under `models/references/market_gap_submission_59821327/` with SHA-256 checksums in `reference_manifest.json`.

### Protocol and leakage controls

Three fixed protocols were used: shuffled five-fold KFold with seeds 42 and 2025, plus five-fold GroupKFold by seller. All candidates share each protocol's exact partitions. The expected asking-price feature is generated with nested OOF training data; the outer validation fold never trains its price model. `n_messages` is absent from predictors; the multitask candidate uses it only as a masked auxiliary label from outer training rows. The held-out labels are used only for MAE scoring. Percentage MAE is always the final metric.

### Executed comparisons

{table}

The HGB percentage baseline uses the archived market-gap feature. The interaction variant adds positive/negative gap magnitudes, clipped squared gap, and interactions with age, mileage, private seller status, and seller ad volume. The fixed ensemble is 50% baseline and 50% interaction model; its weight was selected on KFold 42 and carried unchanged to the other protocols. The nonlinear residual learner is separately evaluated on the baseline: within each outer training set, three inner OOF HGB predictions generate residual labels; a shallow quantile HGB then predicts corrections for the outer validation fold. It uses only gap, vehicle age, mileage, asking price, year, and OOF base prediction. This is leakage-safe but still requires confirmation on a truly untouched holdout before any future leaderboard use.

### Additional candidates and negative results

Training in money units and converting predictions back to discount percentage sharply worsened MAE (HGB: 5.58–7.99; LightGBM: 9.80–15.07). This occurs because dollar-error fitting emphasizes expensive cars, while Kaggle scores equal-weight percentage errors. LightGBM percentage MAE and CatBoost percentage MAE were also weaker than the HGB baseline across the three protocols. CatBoost `MultiRMSEWithMissingValues` with discount and log-message-count outputs produced MAE 3.4830 on KFold 42, worse than 3.3196; `n_messages` as an auxiliary training label did not help in this run.

The OOF price model's mean absolute error on log asking price was about 0.280. Market gap correlated with discount (Spearman 0.267–0.277), while its correlation with baseline residuals was small (0.004–0.034), so this feature has already captured most of the simple monotonic relationship. Yet an OOF residual learner improved MAE on every validation protocol: 3.2836, 3.3018, and 3.2960 versus 3.3196, 3.3402, and 3.3293. Mean gain is about 0.0359 percentage points. The direction repeats on two random partitions and seller-held-out validation; this is a promising but still modest gain, not evidence of a Kaggle score below 3.15.

### New data hypothesis from OOF error diagnostics

Among flexible-price training ads, 16.7% have missing mileage. Their observed discount median/mean are 9.25%/10.48%, compared with 3.65%/5.41% when mileage is present. The baseline's largest-error decile consistently contains older cars (median registration year 2008) and has missing mileage about 43–44% of the time, versus 16.7% overall. This supports testing an explicit interaction between mileage-missingness, age, and seller type, and possibly a separate old/high-uncertainty specialist. These are observed associations, not causal claims; missing mileage may mark a different seller/listing process.

### Reproduction files and limitations

Run `python -m kit.research_advanced_candidates` and `python -m kit.research_oof_residual_correction` from the repository root with the installed environment. Full per-fold outputs and timings are retained in `models/advanced_candidate_results_20261213.json` and `models/oof_residual_correction_results_20261213.json`. Candidate scripts are `kit/research_advanced_candidates.py` and `kit/research_oof_residual_correction.py`. No new full-data model or submission file was produced. The residual-correction results are validation estimates only; the safest candidate for later confirmation is the HGB market-gap model plus the OOF-trained shallow residual correction, because its gain replicated across all three protocols.
"""
cell = {"cell_type": "markdown", "metadata": {}, "source": section.splitlines(keepends=True)}
notebook["cells"].append(cell)
notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Appended executed results to {notebook_path}")
