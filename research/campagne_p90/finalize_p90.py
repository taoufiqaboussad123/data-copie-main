from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
train = pd.read_csv(ROOT / "data/train.csv")
y = train.discount.to_numpy(float)
oof = pd.read_csv(OUT / "supervised_metric_oof.csv")
folds = pd.read_csv(OUT / "supervised_metric_fold_results.csv")
summary = pd.read_csv(OUT / "supervised_metric_summary.csv")

# Segment OOF summaries use feature-only, fixed definitions from the pilot audit.
segments = {
    "all": np.ones(len(train), dtype=bool),
    "negotiable": train.price_firm.eq(0).to_numpy(),
    "old": train.reg_year.le(2011).to_numpy(),
    "km_missing": train.km.isna().to_numpy(),
    "private": train.seller_type.eq("private").to_numpy(),
    "low_price": train.price_mad.le(train.price_mad.quantile(.25)).to_numpy(),
    "old_negotiable_no_km": (train.reg_year.le(2011) & train.price_firm.eq(0) & train.km.isna()).to_numpy(),
}
seg_rows = []
for model in ("metric_A", "metric_B"):
    p = oof[f"pred_{model}"].to_numpy()
    gain = np.abs(y - oof.T4.to_numpy()) - np.abs(y - p)
    for name, mask in segments.items():
        seg_rows.append({"seed": 84471613, "fold": "OOF", "segment_feature": "preset", "segment": name,
                         "model": model, "n": int(mask.sum()), "mae_candidate": float(np.abs(y[mask]-p[mask]).mean()),
                         "mae_T4": float(np.abs(y[mask]-oof.T4.to_numpy()[mask]).mean()),
                         "gain_T4_minus_candidate": float(gain[mask].mean()),
                         "abs_error_share_T4": float(np.abs(y[mask]-oof.T4.to_numpy()[mask]).sum()/np.abs(y-oof.T4.to_numpy()).sum())})
old_segments = pd.read_csv(OUT / "SEGMENT_RESULTS.csv")
if "model" in old_segments.columns:
    old_segments = old_segments.loc[~(old_segments.model.isin(["metric_A", "metric_B"]) & old_segments.fold.eq("OOF"))]
pd.concat([old_segments, pd.DataFrame(seg_rows)], ignore_index=True).to_csv(
    OUT / "SEGMENT_RESULTS.csv", index=False, encoding="utf-8-sig")

# Append preregistered exploratory metric pilot rows; retain all previous records.
exp_path = OUT / "EXPERIMENT_RESULTS.csv"
exp = pd.read_csv(exp_path)
exp = exp.loc[~(exp.experiment.eq("supervised_diagonal_metric") & exp.variant.isin(["metric_A", "metric_B"]))]
new = []
for r in folds.to_dict("records"):
    new.append({"experiment": "supervised_diagonal_metric", "variant": r["model"], "fold": r["fold"],
                "n": r["n"], "mae_candidate": r["MAE"], "mae_T4": r["T4_MAE"],
                "gain_T4_minus_candidate": r["gain_T4_minus_candidate"], "status": "rejected_exploratory",
                "notes": "post-diagnostic pilot; pairwise continuous-target metric (A) or inner seller-CV MAE simplex selection (B); k35 Gaussian h=1; same-seller neighbors excluded"})
for r in summary.to_dict("records"):
    new.append({"experiment": "supervised_diagonal_metric", "variant": r["model"], "fold": "OOF", "n": 5000,
                "mae_candidate": r["MAE"], "mae_T4": r["T4_MAE"], "gain_T4_minus_candidate": r["gain"],
                "status": "rejected_exploratory", "notes": f"seller-bootstrap 95% CI [{r['CI_low']:.5f},{r['CI_high']:.5f}]; folds won {r['folds_won']}/5; residual corr T4 {r['residual_corr_T4']:.4f}"})
pd.concat([exp, pd.DataFrame(new)], ignore_index=True).to_csv(exp_path, index=False, encoding="utf-8-sig")

def fmt(model):
    r = summary.loc[summary.model.eq(model)].iloc[0]
    return f"{r.MAE:.5f} MAE, gain T4-candidat {r.gain:.5f}, IC vendeur [{r.CI_low:.5f}; {r.CI_high:.5f}], {int(r.folds_won)}/5 plis gagnés, corrélation résidus avec T4 {r.residual_corr_T4:.3f}"

metric_section = f"""
## Pilote de métrique supervisée (exploratoire, post-diagnostic)

Après les diagnostics classiques, le résultat initial avait satisfait la règle d'arrêt; l'amendement `SUPERVISED_METRIC_AMENDMENT.md` a néanmoins autorisé deux pilotes simples pour tester directement l'hypothèse centrale, sans élargir la recherche.

- **Objectif A, similarité continue** : métrique diagonale positive sur quatre variables économiques et sept discordances catégorielles. Elle minimise une perte quadratique régularisée entre distance pondérée et différence absolue de cible sur 30 000 paires entraînement à vendeurs distincts, avec normalisation et projection sur le simplexe.
- **Objectif B, médiane directe** : sélection interne, par MAE et GroupKFold vendeur à trois plis, entre 13 métriques positives très proches du poids uniforme. Le mélange conserve 80 % du poids uniforme; une petite pénalité resserre encore les poids. Aucun seuil de cible ou modèle externe n'est utilisé.
- Les deux utilisent k=35 et un noyau gaussien h/d35=1, fixés; voisinages sans annonces du vendeur de requête. Le test externe ne choisit aucun poids. B est réajusté uniquement dans le train du pli externe. Ces scores sont exploratoires car conçus après lecture des diagnostics.

| Pilote | Résultat OOF | Gain vs T4 | IC 95 % bootstrap vendeur | Plis gagnés | Corr. résidus T4 |
|---|---:|---:|---:|---:|---:|
| A — distances de cibles continues | {fmt('metric_A')} |
| B — sélection interne directe MAE | {fmt('metric_B')} |

Les deux perdent sur les cinq plis, et les intervalles de gain sont entièrement négatifs. A échoue aussi à traduire la similarité des distances-cibles en médiane locale précise. B fait mieux qu'A et que les espaces locaux naïfs, mais reste à plus d'un point de T4. Les tableaux de segments et les poids par pli figurent dans `SEGMENT_RESULTS.csv`, `supervised_metric_weights.json` et `supervised_metric_fold_results.csv`. Cette issue invalide l'hypothèse que ces métriques diagonales parcimonieuses rendent un voisinage local compétitif sur ces variables.
"""

p = OUT / "METRIC_LEARNING_DIAGNOSTICS.md"
s = p.read_text(encoding="utf-8")
if "## Pilote de métrique supervisée (exploratoire, post-diagnostic)" not in s:
    s = s.replace("## Résultats OOF primaires", metric_section + "\n## Résultats OOF primaires")
s = s.replace("La distribution de voisinage est trop diffuse pour justifier l'optimisation d'une métrique, une forêt honnête, un Siamese net, ou un correcteur local.",
              "Le premier diagnostic local a déclenché un arrêt précoce; les deux pilotes diagonaux additionnels ont ensuite confirmé l'échec (pertes OOF de 1,02 et 1,61 MAE, 0/5 plis). Une forêt honnête, un Siamese net et un correcteur local ne sont donc pas justifiés.")
s = s.replace("En conséquence, P90 n'entraîne ni objectifs de métrique A/B ni proximité honnête de forêt; il ne sélectionne donc pas artificiellement des poids après observation des plis externes. Aucun résultat empirique à métrique apprise contre distance classique n'est revendiqué. Le diagnostic dit que l'apprentissage additionnel n'est pas justifié; la famille supervisée reste non testée, pas prouvée impossible.",
              "Les objectifs A/B ont été entraînés dans le pilote amendé décrit ci-dessus. Ils perdent sur chacun des cinq plis; cela rejette ces deux formulations diagonales, mais ne prouve pas l'impossibilité de toute métrique supervisée. La proximité honnête de forêt reste non entraînée après cet échec et le résultat antérieur de QRF.")
p.write_text(s, encoding="utf-8")

p = OUT / "ADAPTIVE_MEDIAN.md"
s = p.read_text(encoding="utf-8")
if "## Vérification après métrique supervisée" not in s:
    s += "\n## Vérification après métrique supervisée\n\nLe pilote P90 post-diagnostic n'a pas trouvé de correction : la métrique par différences continues atteint 4,55034 MAE et la sélection directe sous MAE 3,96532, contre 2,94481 pour T4. Le second réduit la perte de la médiane locale classique, sans signal de gain T4 (0/5 plis; IC vendeur [-1,12622; -0,92417]). L'intégration/blending avec T4 est donc arrêtée. Voir `SUPERVISED_METRIC_AMENDMENT.md` et `supervised_metric_oof.csv`.\n"
p.write_text(s, encoding="utf-8")

p = OUT / "FINAL_REPORT.md"
s = p.read_text(encoding="utf-8")
s = s.replace("**Aucun nouveau modèle P90 n'améliore T4.**", "**Aucun nouveau modèle P90 n'améliore T4.**")
s = s.replace("Le protocole d'arrêt préenregistré s'applique avant l'apprentissage d'une métrique ou d'arbres.",
              "Après le diagnostic, deux pilotes diagonaux supervisés très limités ont été exécutés selon un amendement exploratoire; ils échouent également. L'arrêt est maintenu avant proximité honnête d'arbres, Siamese, correction résiduelle ou stacking.")
if "## Pilote de métrique supervisée (exploratoire, post-diagnostic)" not in s:
    s = s.replace("## Ce que le diagnostic apprend", metric_section + "\n## Ce que le diagnostic apprend")
s = s.replace("- **Métrique supervisée (objectifs A/B) :** non entraînée. La médiane locale la plus performante perd de plus d'un point sur tous les plis et segments; la règle d'arrêt exclut une optimisation de métrique plus coûteuse. Aucun résultat n'est revendiqué sur la qualité intrinsèque des deux objectifs.",
              "- **Métrique supervisée (objectifs A/B) :** pilotes exploratoires exécutés après amendement; ils perdent respectivement 1,61 et 1,02 MAE contre T4, avec 0/5 plis gagnés et IC vendeur entièrement négatifs. Ces formulations diagonales sont rejetées.")
s = s.replace("Scripts : `adaptive_median_diagnostic.py`, `summarize_diagnostics.py`.",
              "Scripts : `adaptive_median_diagnostic.py`, `summarize_diagnostics.py`, `supervised_metric_pilot.py`, `finalize_p90.py`.")
s = s.replace("Configuration fixée avant le dépistage : `config.json`", "Configurations et amendement du pilote : `config.json`, `SUPERVISED_METRIC_AMENDMENT.md`")
s = s.replace("`adaptive_median_oof.csv`; résultats et segments : `EXPERIMENT_RESULTS.csv`", "`adaptive_median_oof.csv`, `supervised_metric_oof.csv`; résultats et segments : `EXPERIMENT_RESULTS.csv`")
p.write_text(s, encoding="utf-8")

config_path = OUT / "config.json"
config = json.loads(config_path.read_text(encoding="utf-8"))
config["decision_after_diagnostics"] = "Initial local medians triggered the preregistered stop; an explicit post-diagnostic amendment ran only two low-cost diagonal metric pilots A/B. Both lost on all 5 outer folds and seller-bootstrap CIs were negative; stopped before honest trees, Siamese, residual correction, or blending."
config["pilot_amendment"] = "SUPERVISED_METRIC_AMENDMENT.md"
config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

# Rebuild the artifact checksum manifest last, excluding the manifest itself.
import hashlib
manifest = {"sha256": {}}
for f in sorted(OUT.iterdir()):
    if f.is_file() and f.name != "ARTIFACT_MANIFEST.json":
        manifest["sha256"][f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
(OUT / "ARTIFACT_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("P90 reports, results, segment table, config, and artifact manifest finalized.")
