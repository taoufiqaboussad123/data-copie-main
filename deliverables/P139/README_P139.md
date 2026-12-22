# P139 — reconstructed fully nested LightGBM residuals (not performed here)

P135 tested the spatial signal with a new independent fully nested ordinal HGB. Its raw model is weaker than P110. P139 instead reuses the original **P110 fresh model** source and archives, not the unrecovered P83 CDF. Local environment has no LightGBM; no real P139 result exists. A synthetic self-test validates the field, monotonicity, same-seller exclusion, and meta solver. The separate cached-math test checks P116 and P133 reconstruction without training LightGBM. This is not P91/P83 historical parity.

## Requirements
- Original repository with data/train.csv, research/campagne_p22, research/campagne_p28, kit, all P110 dependencies; train hash must match.
- Original P110 LightGBM environment recommended (Python, numpy, pandas, sklearn, scipy, LightGBM matching archive result.json). Do not change P110 historical source to pass the check.
- P110 archive folder for group fold 1 (fresh_cdf.npz, inner_1.npz through inner_3.npz, inner_registry.json, result.json).
- P106/P116/P133 group CDF archives, same indices.

From the root in PowerShell:
```powershell
python deliverables/P139/p139_nested_p110.py --self-test
python deliverables/P139/p139_nested_p110.py --root . --archive p111_work/p110_import/p110_fresh_group1 --fold 1 --p116-cdf p116_work/cdf_1.npz --parity-only --out p139_parity_group1
```
The second command refits original P110 outer model and all three inner raw models with exactly the original seeds and asserts all arrays match <=1e-8. It also replays P116 CDF and asserts float32 cache parity <=1e-6. Requires all source SHA256 equal to the source recorded by P110. It takes real model-training time. If the path to P110 archive is different, change only --archive. Locate with:
```powershell
Get-ChildItem -Recurse -Filter fresh_cdf.npz | Select-Object FullName
```
If parity fails, stop and send parity.json + environment.json. Do NOT loosen thresholds. Output must be a new directory on each invocation (e.g. --out p139_parity_group1_retry1). This deliberately prevents overwriting run history.

If parity passes:
```powershell
python deliverables/P139/p139_nested_p110.py --root . --archive p111_work/p110_import/p110_fresh_group1 --fold 1 --p106-cdf p106_work/group_cdf_1.npz --p116-cdf p116_work/cdf_1.npz --p133-cdf p133_work/cdf_1.npz --out p139_full_group1
```
Repeat for fold 3 by replacing all fold-1 suffixes and --fold 1 with 3. The full command rechecks parity before six new subfold P110 raw fits (2 subfolds inside each of the 3 original reference folds). Each meta residual then excludes the entire seller's raw and calibration chain. The P133 field is learned using those residuals only; reference field regression may still have cross-dependence among residuals, but outer query labels are never used before scoring. No test predictions, no submission. Send ZIP of the two output folders; include result.json, oof.csv, parity.json, nested_registry.json, environment.json, cdf.npz and all sub_*.npz. Do not submit automatically.

Matched control P116 and P133 use same group split. Target for candidate promotion: at least .03 lower MAE than P133 on weighted pooled two pilots, both positive, conditional seller-bootstrap lower >0; not independent confirmation. If passed extend to remaining 3 unchanged. If not, stop. Cannot compare group MAE directly to P104 historical score or promise 2.32.

## Safety of files
Only output directories newly created under --out; no existing artifacts modified. The runner writes partially completed diagnostics on failure, so never delete them merely to retry.
