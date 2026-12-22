"""P17: remove service_history only from S5/S6 auxiliary valuation designs."""
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd

from research.campagne_01 import validation as val, decote as dec
from research.campagne_p9 import run_lambda_screen as s5
from research.campagne_p10 import run_rank2_screen as s6

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = 947123
BOOT_SEED = 17017
N_BOOT = 5000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    train_path = ROOT / "data/train.csv"
    p9_path = ROOT / "research/campagne_p9/lambda12_oof_predictions.npz"
    p10_path = ROOT / "research/campagne_p10/rank2_full_oof_predictions.npz"
    assert sha(train_path) == "a9a51a3cd9088a077227bf3af4543fbcf6af9221d822b3696ac81aedcacbeab0"
    assert sha(p9_path) == "402af186c15c2b9ba83ff1a5d1b5904bd15a5e155d19eb6724513180b8c7f34c"
    assert sha(p10_path) == "7061b629abc63ac03aab5fad30675ad576bea708de4d491e290ab586a5db33d3"
    assert len(val.T) == 5000 and val.T.id.is_unique

    # Align the archived references by original row index; do not refit them.
    with np.load(p9_path) as z:
        ref_idx, ref_fold, ref_s5 = z["idx"].copy(), z["fold"].copy(), z["lambda1"].copy()
    with np.load(p10_path) as z:
        i10, f10, ref_s6 = z["idx"].copy(), z["fold"].copy(), z["rank2"].copy()
    assert np.array_equal(ref_idx, i10) and np.array_equal(ref_fold, f10)
    p9 = np.full(5000, np.nan); p10 = np.full(5000, np.nan); pfold = np.full(5000, -1)
    p9[ref_idx] = ref_s5; p10[ref_idx] = ref_s6; pfold[ref_idx] = ref_fold
    y = val.T.discount.to_numpy(float).copy()
    assert abs(np.mean(np.abs(y - (p9+p10)/2)) - 3.1590342974982013) < 1e-10

    # In decote.design this is the sole service-history term. The final discount
    # model uses validation.features, a separate function left entirely intact.
    original_design = dec.design
    design_keys = {key for row in original_design(val.T.iloc[:1]) for key in row}
    history_keys = {key for key in design_keys if key.startswith("service_history=")}
    assert history_keys == {"service_history=nan"} or len(history_keys) == 1, history_keys
    assert not any("service_history" in key and not key.startswith("service_history=") for key in design_keys)

    def auxiliary_design_without_history(raw):
        return [
            {k: v for k, v in row.items() if not k.startswith("service_history=")}
            for row in original_design(raw)
        ]

    # S5 decote.ridge and S6 covariate_design both call this function; no final
    # discount feature code calls it. This scoped replacement affects only those
    # auxiliary matrices during P17.
    dec.design = auxiliary_design_without_history
    val.protocols[s5.name if hasattr(s5, "name") else "p9_lambda"] = (SEED, False)
    val.protocols[s6.NAME] = (SEED, False)
    candidate_s5 = np.full(5000, np.nan)
    candidate_s6 = np.full(5000, np.nan)
    fold_sec = []
    started = time.perf_counter()
    try:
        for fold, (itr, iva) in enumerate(val.partitions("p9_lambda"), 1):
            original_target = val.T.loc[iva, "discount"].copy()
            yback = val.Y.copy()
            val.Y = dec.Y = yback.copy()
            val.T.loc[iva, "discount"] = np.nan
            val.Y[iva] = np.nan
            t0 = time.perf_counter()
            try:
                tr, va = val.T.iloc[itr], val.T.iloc[iva]
                # Run both unchanged architectures and hyperparameters, one at a time.
                pred5, _ = s5.run_candidate(tr, va, itr, fold, SEED, False, 1.0)
                pred6, _ = s6.run_candidate(tr, va, fold, SEED, False)
                candidate_s5[iva] = pred5
                candidate_s6[iva] = pred6
                fold_sec.append(time.perf_counter() - t0)
                print(json.dumps({"fold": fold,
                    "reference_fold": int(np.unique(pfold[iva])[0]),
                    "mae_ref_blend": float(np.mean(np.abs(original_target.to_numpy(float) - (p9[iva]+p10[iva])/2))),
                    "mae_p17_s5": float(np.mean(np.abs(original_target.to_numpy(float) - pred5))),
                    "mae_p17_s6": float(np.mean(np.abs(original_target.to_numpy(float) - pred6))),
                    "seconds_fold": fold_sec[-1], "seconds_total": time.perf_counter()-started}), flush=True)
                assert np.all(pfold[iva] == fold)
            finally:
                val.T.loc[iva, "discount"] = original_target
                val.Y = dec.Y = yback
    finally:
        dec.design = original_design

    assert np.isfinite(candidate_s5).all() and np.isfinite(candidate_s6).all()
    cand_blend = (candidate_s5 + candidate_s6) / 2
    reference = (p9 + p10) / 2
    # Save raw aligned predictions immediately; historical OOF files remain untouched.
    np.savez_compressed(OUT/"p17_oof_predictions.npz", idx=np.arange(5000), fold=pfold,
        reference_s5_p9=p9, reference_s6_p10=p10, reference_p12_blend=reference,
        p17_s5_no_history= candidate_s5, p17_s6_no_history=candidate_s6,
        p17_blend_50_50=cand_blend)

    df = val.T.copy()
    df["truth"] = y
    df["fold"] = pfold
    df["reference"] = reference
    df["p17_s5"] = candidate_s5
    df["p17_s6"] = candidate_s6
    df["p17_blend"] = cand_blend
    models = {"P12 reference 50/50": reference, "P17 S5 auxiliary sans entretien": candidate_s5,
              "P17 S6 auxiliary sans entretien": candidate_s6, "P17 blend 50/50": cand_blend}
    sellers = df.seller_id.astype(str).to_numpy()
    unique, codes = np.unique(sellers, return_inverse=True)
    rng = np.random.default_rng(BOOT_SEED)
    gains = {name: np.abs(y-reference) - np.abs(y-pred)
             for name, pred in models.items() if name != "P12 reference 50/50"}
    boot = {name: np.empty(N_BOOT) for name in gains}
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        row_w = w[codes]
        denom = row_w.sum()
        for name, g in gains.items():
            boot[name][b] = np.sum(row_w * g) / denom

    summary = {"baseline_mae": float(np.mean(np.abs(y-reference))),
        "reference_matches_p12": abs(float(np.mean(np.abs(y-reference)))-3.1590342974982013)<1e-10,
        "seed": SEED, "folds": 5, "fold_seconds": fold_sec,
        "elapsed_seconds": time.perf_counter()-started, "bootstrap_seed": BOOT_SEED,
        "bootstrap_reps": N_BOOT, "bootstrap_cluster": "seller_id", "scores": {},
        "fold_scores": [], "segments": [], "history_residual_contrast": {},
        "reserved_splits_used": [], "test_data_used": False, "external_data": False,
        "pretrained_models": False, "submission_created": False}
    for name, pred in models.items():
        loss = np.abs(y-pred)
        record = {"mae": float(loss.mean()), "gain_vs_p12": float(np.mean(np.abs(y-reference))-loss.mean())}
        if name != "P12 reference 50/50":
            record["gain_ci95_seller_bootstrap"] = [float(np.quantile(boot[name], .025)),
                                                       float(np.quantile(boot[name], .975))]
        summary["scores"][name] = record
        for fold in range(1,6):
            m = pfold == fold
            summary["fold_scores"].append({"fold":fold,"model":name,"n":int(m.sum()),
                "mae":float(loss[m].mean()), "gain_vs_p12":float(np.mean(np.abs(y[m]-reference[m])-loss[m]))})

    masks = {
        "all": np.ones(len(df), bool), "seller_dealer": df.seller_type.eq("dealer").to_numpy(),
        "seller_private": df.seller_type.eq("private").to_numpy(),
        "firm": df.price_firm.eq(1).to_numpy(), "negotiable": df.price_firm.eq(0).to_numpy(),
        "km_missing": df.km.isna().to_numpy(), "km_observed": df.km.notna().to_numpy(),
        "old_le_2011": df.reg_year.le(2011).to_numpy(), "recent_gt_2011": df.reg_year.gt(2011).to_numpy(),
        "neg_dealer": (df.price_firm.eq(0)&df.seller_type.eq("dealer")).to_numpy(),
        "neg_private": (df.price_firm.eq(0)&df.seller_type.eq("private")).to_numpy(),
        "neg_km_missing": (df.price_firm.eq(0)&df.km.isna()).to_numpy(),
        "neg_old_no_km": (df.price_firm.eq(0)&df.reg_year.le(2011)&df.km.isna()).to_numpy(),
    }
    masks.update({"history_"+str(k): df.service_history.fillna("absent").eq(k).to_numpy()
                  for k in df.service_history.fillna("absent").unique()})
    for seg, m in masks.items():
        if not m.any(): continue
        for name, pred in models.items():
            loss = np.abs(y[m]-pred[m])
            summary["segments"].append({"segment":seg,"model":name,"n":int(m.sum()),
                "sellers":int(df.loc[m,"seller_id"].nunique()),"mae":float(loss.mean()),
                "gain_vs_p12":float(np.mean(np.abs(y[m]-reference[m])-loss.mean()))})
    # This is the secondary directional diagnostic pre-registered in P17.
    hist = df.service_history.fillna("absent").astype(str).to_numpy()
    for name, pred in [("P12",reference),("P17 blend",cand_blend)]:
        residual=y-pred
        by={k:float(np.median(residual[hist==k])) for k in np.unique(hist)}
        summary["history_residual_contrast"][name]={"median_residual_by_history":by,
            "non_minus_oui":by.get("non",np.nan)-by.get("oui",np.nan)}

    pd.DataFrame(summary["fold_scores"]).to_csv(OUT/"p17_fold_scores.csv",index=False,float_format="%.8f")
    pd.DataFrame(summary["segments"]).to_csv(OUT/"p17_segment_scores.csv",index=False,float_format="%.8f")
    (OUT/"p17_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,allow_nan=False), flush=True)


if __name__ == "__main__": main()
