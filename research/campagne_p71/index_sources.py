"""Index des sources scientifiques locales, sans lecture des données ni entraînement."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent
old = json.loads((root / "research/campagne_p65/index_historique.json").read_text(encoding="utf8"))
index = {int(row["campaign"][1:]): row["documents"] for row in old}
for n in range(4):
    index[n] = ["research/campagne_01/RAPPORT.md", "research/campagne_01/bilan/TABLEAUX.md"]
index[3] += ["research/confirmation_p3/BILAN.md"]
for n, names in {
    65: ["campagne_p65/BILAN.md"],
    66: ["campagne_p66/BILAN.md"],
    67: ["campagne_p67/BILAN.md"],
    68: ["campagne_p68/RAPPORT.md", "campagne_p68/PROPOSITIONS.md"],
    69: ["campagne_p69/BILAN.md", "campagne_p69/CLOTURE.md"],
    70: ["campagne_p70/BILAN.md", "campagne_p70/AMENDEMENT.md"],
}.items():
    index[n] = ["research/" + name for name in names]
rows = []
for n in range(71):
    docs = []
    for name in dict.fromkeys(index.get(n, [])):
        p = root / name
        # Restrict to scientific documentation, including protocols listed by P65.
        if p.is_file() and p.suffix.lower() in {".md", ".py"}:
            docs.append({"path": name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    rows.append({"campaign": f"P{n}", "documents": docs})
(out / "sources.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf8")
