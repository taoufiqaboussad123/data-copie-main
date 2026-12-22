"""Audit descriptif hors ligne. Aucun entraînement ni écriture."""
from pathlib import Path
import hashlib
import json
import pandas as pd

root = Path(__file__).resolve().parents[2]
models = root / "models"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    print("SHA256 OK", path.name)


if __name__ == "__main__":
    archive = models / "references/market_gap_submission_59821327"
    for item in read(archive / "reference_manifest.json")["items"].values():
        name = item["archive_file"]
        verify(archive / name, item["sha256"])
        for folder in ("models", "kit", "submissions"):
            if (root / folder / name).exists():
                verify(root / folder / name, item["sha256"])
    local = read(models / "references/best_local_oof_residual_correction_20261213.json")
    for name, digest in local["sha256"].items():
        verify(root / ("kit" if name.endswith(".py") else "models") / name, digest)
    train, test, sample = [pd.read_csv(root / "data" / (s + ".csv"))
                           for s in ("train", "test", "sample_submission")]
    assert test.id.equals(sample.id) and not test.id.isin(train.id).any()
    for data in (train, test):
        assert data.id.is_unique
        print(data.shape, data.isna().sum().loc[lambda s: s > 0].to_dict())
        print(pd.crosstab(data.seller_type, data.price_mad < 1000))
        print(pd.crosstab(data.seller_type, data.engine_l > 10))
        cc = data.engine_l > 10
        print("Vendeurs cc, vendeurs mixtes", data.loc[cc, "seller_id"].nunique(),
              (cc.groupby(data.seller_id).nunique() > 1).sum())
        print("Prix hors grille après conversion hypothétique",
              (data.price_mad.where(data.price_mad >= 1000, data.price_mad * 1000) % 500 != 0).sum())
    print(pd.crosstab(test.seller_type, test.seller_id.isin(train.seller_id)))
    print(train.groupby(["price_firm", "seller_type"]).discount.agg(
        ["size", "median", "sum", lambda x: x.eq(0).sum(), lambda x: x.eq(.3).sum()]))
    results = read(models / "missingness_local_results_20261213.json")["protocol_results"]
    refs = [r["models"]["reference_current_oof_correction"] for r in results]
    groups = pd.DataFrame(refs[0]["subgroups"]).T[["n"]]
    groups["mae"] = pd.DataFrame([{
        k: v["mae"] for k, v in r["subgroups"].items()} for r in refs]).mean()
    groups["contribution"] = groups.n * groups.mae / len(train)
    print(groups)
    fixed = train.loc[train.price_firm == 1, "discount"].sum() / len(train)
    for goal in (3, 2.5):
        print(goal, "MAE requise sur les négociables", (goal - fixed) / train.price_firm.eq(0).mean())
