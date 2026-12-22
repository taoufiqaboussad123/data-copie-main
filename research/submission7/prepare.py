"""S7 hors ligne. Depuis la racine : python -B -m research.submission7.prepare"""
import csv
import hashlib
import io
import json
from decimal import Decimal, localcontext
from pathlib import Path

from kit.check_submission import check

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
SUB = ROOT / "submissions"
S5 = SUB / "submission5_decote_net_20261213.csv"
S6 = SUB / "submission_p10_rank2_decote_net_20261214.csv"
OUT = SUB / "submission7_blend_s5_s6.csv"
TEST = ROOT / "data/test.csv"
SAMPLE = ROOT / "data/sample_submission.csv"
EXPECTED = {
    S5: "eb1240c1773aa6be554380bf872b6bad19db96cfab9d8fba3d8577303c2bbd92",
    S6: "32e1ee2614d0f2c62dc5aede367390effe5f7ce921f644812cce64a837d5d462",
    TEST: "16fb354440f41216043d00b0fd4933fba2c4533d6dee06e96350363db2b90241",
    SAMPLE: "ff8f7951d7c974096689546c681e0b3654352368c758a03e23ddf967230370c0",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if path != TEST:
            require(reader.fieldnames == ["id", "discount"], path)
        rows = list(reader)
    ids = [r["id"] for r in rows]
    require(len(rows) == len(set(ids)) == 3000 and all(ids), path)
    require(all(None not in r for r in rows), path)
    return ids, rows


def predictions(path, ids):
    keys, rows = read(path)
    require(keys == ids, f"Identifiants ou ordre différents dans {path}")
    values = [Decimal(r["discount"]) for r in rows]
    require(all(v.is_finite() and 0 <= v <= 100 for v in values), path)
    return values


def preserve(path, content):
    if path.exists():
        require(path.read_bytes() == content, f"Fichier existant différent : {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def main():
    for path, expected in EXPECTED.items():
        require(digest(path) == expected, f"Empreinte inattendue : {path}")
    ids, test = read(TEST)
    require(read(SAMPLE)[0] == ids, "Ordre du modèle officiel différent")
    fixed = [j for j, r in enumerate(test) if r["price_firm"] == "1"]
    a, b = predictions(S5, ids), predictions(S6, ids)
    with localcontext() as ctx:
        ctx.prec = 64
        mix = [(x + z) / 2 for x, z in zip(a, b)]
        require(len(fixed) == 736 and all(mix[j] == 0 for j in fixed), "Prix fermes")
        buf = io.StringIO(newline="")
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["id", "discount"])
        writer.writerows((key, format(v, "f")) for key, v in zip(ids, mix))
        preserve(OUT, buf.getvalue().encode("utf-8"))
        saved = predictions(OUT, ids)
        require(all(2*v == x+z for v, x, z in zip(saved, a, b)), "Moyenne inexacte")
        check(OUT)
        require(all(digest(p) == h for p,h in EXPECTED.items()), "Sources modifiées")
        manifest = dict(recipe="S7 = (S5 + S6) / 2", arithmetic="Decimal, no clipping or rounding",
                        sha256={p.relative_to(ROOT).as_posix():digest(p) for p in
                                [*EXPECTED, OUT, Path(__file__).resolve(), ROOT/"kit/check_submission.py"]},
                        shape=[len(ids),2], exact_means=len(saved), fixed_zero=len(fixed),
                        unique_ids=len(set(ids)), aligned_to_test_and_sample=True,
                        min=str(min(saved)),max=str(max(saved)),mean=str(sum(saved)/len(saved)),
                        zero_count=saved.count(Decimal(0)), official_check="OK",
                        local_reference=dict(seed=947123,folds=5,mae=3.1590342974982013),
                        training=False,upload=False)
    preserve(D/"manifest.json", (json.dumps(manifest,indent=2)+"\n").encode())
    print(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    main()
