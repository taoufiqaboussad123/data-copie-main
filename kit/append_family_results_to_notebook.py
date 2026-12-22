"""Append executed family-diversification results to the research notebook."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / "notebooks" / "mae_model_improvement.ipynb"
res = json.loads((root / "models" / "family_diversification_results_20261213.json").read_text(encoding="utf-8"))
nb = json.loads(path.read_text(encoding="utf-8"))
heading = "## New model families and partial pooling - 13 December 2026"
if any(heading in "".join(c.get("source", [])) for c in nb["cells"]):
    raise SystemExit("Family results already recorded; refusing to duplicate.")
protocols = res["protocol_results"]
models = list(protocols[0]["models"])
labels = {
    "reference_current_oof_residual_candidate": "Retained HGB + OOF residual correction",
    "pooled_old_recent_x_missingkm": "Partial pooling: age × missing mileage",
    "pooled_listing_completeness_residual": "Partial pooling: listing completeness",
    "mlp_direct": "Tabular MLP, direct target",
    "mlp_distilled_alpha_0.25": "MLP distilled, α=0.25",
    "mlp_distilled_alpha_0.5": "MLP distilled, α=0.50",
    "mlp_distilled_alpha_1": "MLP distilled, α=1.00",
}
table = "| Candidate | KFold 42 | KFold 2025 | GroupKFold seller | Mean |\n|---|---:|---:|---:|---:|\n"
for name in models:
    vals = [p["models"][name]["mae"] for p in protocols]
    table += "| %s | %.4f | %.4f | %.4f | %.4f |\n" % (labels[name], *vals, sum(vals)/len(vals))
blend = res["family_blend_selected_on_KFold42"]
bm = [x["mae"] for x in blend["confirmations"]]
table += "| 90%% reference + 10%% direct MLP (selected on KFold 42) | %.4f | %.4f | %.4f | %.4f |\n" % (*bm, sum(bm)/len(bm))

corr = [p["models"]["mlp_direct"]["error_correlation_with_reference"] for p in protocols]
section = f"""{heading}

All comparisons reuse the same outer partitions as the retained candidate. No external dataset or pretrained checkpoint was loaded.

### Hypotheses and execution

**Teacher–student distillation.** Hypothesis: a teacher can exploit training-only `n_messages` and transfer information to an inference-time student. Within each outer training fold, a 3-fold OOF HGB teacher receives `n_messages` plus a missingness flag; its OOF predictions are mixed with the observed discount as `(1-α)y + α teacher_oof`. The student is a feature-only MLP and never receives `n_messages`. Tested α=0.25, 0.50, 1.00. This is nested against the outer fold and avoids teacher in-sample pseudo-labels.

**Small tabular neural net.** Direct and distilled students use `MLPRegressor((64,32), ReLU, Adam, alpha=0.03, batch_size=64, learning_rate=0.0007, max_iter=240, early_stopping=True, validation_fraction=0.15, n_iter_no_change=18)`. Numeric features are imputed and standardized; categorical features are one-hot encoded with rare levels grouped at frequency 20. The five fold fits typically stopped after 29–38 epochs, limiting overfit and runtime.

**Partial pooling.** Hard segmentation previously hurt. This experiment instead shrinks OOF residual medians for four age × mileage-availability groups toward the global OOF median, with a predeclared λ=100. A second version pools by listing-completeness buckets (0, 1, 2, 3+ missing fields), using the same shrinkage. Both use residuals from predictions outside each row's inner fold.

### Results

{table}

Distillation did not make the MLP competitive with the retained HGB residual candidate. α=0.25 was best on KFold 42 and GroupKFold, while α=0.50 was best on KFold 2025; the inconsistency argues against a stable distillation gain. Partial pooling is also consistently worse by about 0.026–0.032 MAE. These results keep the earlier hard-segmentation and OOF-completeness failures in context: shrinkage reduces variance but these particular group residuals add little beyond the HGB residual function.

### Different-family error complementarity

The direct MLP's OOF residual correlation with the retained model was {corr[0]:.3f}, {corr[1]:.3f}, and {corr[2]:.3f}. This is less than 1, but its own MAE is about 3.63–3.68. A 10% MLP blend selected on KFold 42 improved that split by only about 0.0009, improved KFold 2025 by about 0.0032, and worsened GroupKFold by about 0.0016. The errors are somewhat different but the MLP is too weak for a reliable ensemble gain; no ensemble is retained.

### TabPFN eligibility and resources

The repository README points to competition-specific rules and says those rules govern. The linked rules page could not be retrieved in this environment, and the README itself does not explicitly authorize pretrained models. Kaggle's general competition guidance says external data use depends on the specific competition rules ([Kaggle competition documentation](https://www.kaggle.com/docs/competitions?lor=19)). Under the requested “explicitly allowed” condition, TabPFN was not run. The local environment also has neither the `tabpfn` package nor PyTorch installed; no package or pretrained weights were downloaded. Therefore there is no TabPFN score to report.

### Conclusion

The 3.2938 candidate remains unchanged as the best local reference; the strictly nested variant remains a second methodological control. The strongest new result is negative: none of privileged-message distillation, this regularized MLP, partial pooling, or a cross-family blend gives a repeatable gain on the three validation protocols. The fold scores, standard deviations, residual correlations, stopping iterations, and fixed-blend confirmations are preserved in `models/family_diversification_results_20261213.json`; the reproduction script is `kit/research_model_families_20261213.py`. No submission, commit, push, pretrained download, or full-data refit was performed.
"""
nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": section.splitlines(keepends=True)})
path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Updated {path}")
