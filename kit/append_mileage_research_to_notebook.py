"""Record the executed mileage/missingness audit and candidates in the notebook."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
nb_path = root / "notebooks" / "mae_model_improvement.ipynb"
results_path = root / "models" / "missingness_local_results_20261213.json"
pattern_path = root / "models" / "missingness_patterns_20261213.json"
results = json.loads(results_path.read_text(encoding="utf-8"))
patterns = json.loads(pattern_path.read_text(encoding="utf-8"))
nb = json.loads(nb_path.read_text(encoding="utf-8"))
heading = "## Mileage missingness investigation - 13 December 2026"
if any(heading in "".join(c.get("source", [])) for c in nb["cells"]):
    raise SystemExit("Mileage investigation is already in the notebook; refusing duplicate section.")

protocols = results["protocol_results"]
model_names = list(protocols[0]["models"])
labels = {
    "reference_current_oof_correction": "Retained OOF residual candidate",
    "reference_strict_nested_oof_correction": "Strictly nested residual correction",
    "explicit_missingness_interactions": "Missingness flags + age/gap interactions",
    "specialist_km_missing": "Separate HGB for missing km",
    "specialist_old_2011_or_earlier": "Separate HGB for older cars",
    "specialist_three_segments": "Missing km / old / newer specialists",
    "oof_km_imputation": "OOF mileage imputation + HGB",
    "weighted_knn_k15": "Weighted median KNN, k=15",
    "weighted_knn_k35": "Weighted median KNN, k=35",
}
table = "| Model | KFold 42 | KFold 2025 | GroupKFold seller |\n|---|---:|---:|---:|\n"
for model in model_names:
    table += "| %s | %.4f | %.4f | %.4f |\n" % (
        labels[model], *(p["models"][model]["mae"] for p in protocols))
blend_rows = results["fixed_knn_blends_selected_on_seed42"]
table += "| 90%% retained candidate + 10%% KNN k=15 | %.4f | %.4f | %.4f |\n" % tuple(
    next(r["mae"] for r in blend_rows if r["knn_k"] == 15 and r["protocol"] == p["protocol"]) for p in protocols)

km = next(x for x in patterns["missingness_by_feature"] if x["feature"] == "km")
msg = next(x for x in patterns["missingness_by_feature"] if x["feature"] == "n_messages")
miss_lines = "\n".join(
    "| %s | %.1f%% | %.1f%% | %+.1f pp | %.2f |" % (
        x["feature"], 100*x["train_missing_rate"], 100*x["test_missing_rate_or_absent"],
        100*x["train_test_rate_delta"], x.get("median_discount_difference", float("nan")))
    for x in patterns["missingness_by_feature"] if x["train_missing_rate"] or x["test_missing_rate_or_absent"])

subgroups = [p["models"]["reference_current_oof_correction"]["subgroups"] for p in protocols]
subgroup_table = "| Groupe flexible | KFold 42 | KFold 2025 | GroupKFold vendeur | n |\n|---|---:|---:|---:|---:|\n"
for key, label in [("all_flexible", "Toutes annonces négociables"), ("km_missing", "Kilométrage manquant"),
                    ("km_observed", "Kilométrage disponible"), ("old", "Immatriculées en 2011 ou avant"),
                    ("newer", "Plus récentes"), ("old_and_km_missing", "Anciennes + kilométrage manquant")]:
    n = subgroups[0][key]["n"]
    subgroup_table += "| %s | %.3f | %.3f | %.3f | %d |\n" % (label,
        subgroups[0][key]["mae"], subgroups[1][key]["mae"], subgroups[2][key]["mae"], n)

section = f"""{heading}

### Protocole et contrôle du risque de fuite

All three model protocols use the same partitions as the retained best local candidate: shuffled 5-fold KFold with seeds 42 and 2025, and 5-fold GroupKFold by seller. The retained candidate is rerun here and reproduces MAEs 3.2836, 3.3018, and 3.2960. Every prediction for an outer fold is built without its labels or rows in fitted transforms. `n_messages` is excluded as an input because it is entirely missing in the test table.

The original residual corrector's outer validation was already held out: the expected-price model, base HGB, OOF residuals, and residual corrector were fitted using outer-training data only. In the inner OOF residual generation, the imputer/one-hot schema had been fit once on the whole outer-training portion, which includes inner held rows but uses no discount labels from them. A stricter control refit the price model and preprocessor within each residual inner fold. Its results are shown below. It is slightly worse on KFold 42 and 2025, and effectively tied / slightly better on grouped validation. Thus the observed gain does not appear to be caused by outer-fold leakage; the stricter procedure remains a useful conservative alternative.

### Test de nouvelles approches sur les mêmes plis

{table}

The explicit missingness family adds missing flags, total missing count, and interactions for missing mileage with old age, log-price, and expected-price gap. Mileage imputation predicts log-kilometres from other in-challenge fields only; missing training rows get inner-OOF imputations. The OOF imputer's absolute mileage error is approximately 651–699 km in the validation folds, but using those estimates as inputs worsens discount MAE. Specialist models use a fixed threshold (registration year <= 2011) and fallback to the common model outside each specialist's segment. The three-way split is missing km / observed km and old / observed km and newer. The local model uses a distance-weighted median among similar negotiable ads, with k=15 or k=35. A 10% KNN blend was selected on KFold 42 and did not help either confirmation protocol.

### Training/test missingness and target associations

Rates are computed from the actual train and test files. Median discount differences below compare missing versus observed values among negotiable-price training ads only, to avoid the structural zeros from firm-price ads.

| Variable | Train missing | Test missing/absent | Difference | Median discount difference (missing - observed), pp |
|---|---:|---:|---:|---:|
{miss_lines}

For mileage, the missing rate is similar between train (16.32%) and test (15.40%). Among negotiable training ads, it is 16.71%; median discount is 9.25% with mileage missing versus 3.65% when present (+5.60 points). Zero-discount rates are nearly alike (19.6% and 20.5%), so the association is not just more zero discounts. `n_messages` is 10.28% missing in training and entirely unavailable in test, so it cannot be an inference feature.

Missingness count is also associated with the target: median discount is 2.9% for records with no missing predictors, 4.0% with one, 4.7% with two, and 5.65% with three. Counts above four are small, so those estimates are noisy. Co-missing pairs are retained in the JSON; the most striking lift involving fuel has very few cases and should not be overinterpreted.

### Error profiles and interpretation

{subgroup_table}

The hardest profile is old cars with mileage absent (n=492; MAE 6.63–6.77 across protocols). Newer cars with observed mileage are much easier (MAE 2.72–2.76). Private sellers also have higher errors than dealers, but the gap is smaller. The train/test missing rates for most ordinary vehicle fields are close: color has the largest modest shift (20.9% to 23.5%, +2.6 pp); version and service history shift about +1–1.5 pp.

The statistical association between missing mileage and larger discounts suggests that missingness contains information about the listing or seller process. It does not mean imputed mileage explains the discount: this imputation experiment was leakage-safe and worsened overall MAE. Segment specialists also had too few examples / too much within-group variability, and exact local similarity was weak in this high-dimensional, heterogeneous dataset. Large residuals may instead depend on negotiation context absent from the public features.

### Reproducibility and artifacts

Run `python -m kit.research_missingness_local_20261213` and `python -m kit.analyze_missingness_patterns_20261213` from the repository root. Full model fold scores, subgroup errors, imputer diagnostics, and train/test missingness/co-occurrence statistics are preserved in `models/missingness_local_results_20261213.json` and `models/missingness_patterns_20261213.json`. No files from the existing submitted model were overwritten, and no full-data refit or Kaggle submission was made.
"""

nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": section.splitlines(keepends=True)})
nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

# A small pointer/manifest preserves the current local candidate without implying
# that it is a newly fitted all-data model artifact.
ref_path = root / "models" / "references" / "best_local_oof_residual_correction_20261213.json"
ref_path.parent.mkdir(parents=True, exist_ok=True)
ref_scores = {p["protocol"]: p["models"]["reference_current_oof_correction"]["mae"] for p in protocols}
manifest = {"candidate": "market_gap_hgb_plus_oof_hgb_residual_correction",
            "reference_type": "reproducible_cross_validation_candidate_recipe_not_full_data_fitted_bundle",
            "mean_cv_mae": float(sum(ref_scores.values()) / len(ref_scores)),
            "protocol_mae": ref_scores,
            "residual_model": {"loss": "quantile", "quantile": 0.5, "max_iter": 120,
                               "max_leaf_nodes": 7, "min_samples_leaf": 45,
                               "learning_rate": 0.04, "l2_regularization": 8},
            "base_model_parameters_source": "kit/research_features.py::HGB_PARAMS",
            "training_recipe": "kit/research_oof_residual_correction.py",
            "outer_validation_reproduction_and_audit": "kit/research_missingness_local_20261213.py",
            "results": "models/oof_residual_correction_results_20261213.json",
            "nested_validation_results": "models/missingness_local_results_20261213.json",
            "external_data_used": False, "n_messages_used_as_predictor": False,
            "kaggle_submission_created": False,
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [root / "kit" / "research_oof_residual_correction.py",
                        root / "kit" / "research_missingness_local_20261213.py",
                        results_path]}}
ref_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Updated {nb_path}")
print(f"Saved local candidate reference {ref_path}")
