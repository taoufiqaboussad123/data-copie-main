"""Empreintes des artefacts P42, sans entraînement."""
from pathlib import Path
import hashlib, json

out=Path(__file__).resolve().parent
root=out.parents[1]
paths=[p for p in out.iterdir() if p.is_file() and p.name!='manifest.json']
sources=['data/train.csv','research/campagne_p31/oof_aligned.npz',
         'research/campagne_p36/model.py','research/campagne_p20/run_p20a.py']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
record=dict(artifacts={p.name:sha(p) for p in sorted(paths)},
            sources={p:sha(root/p) for p in sources},reserved_seeds_used=[])
(out/'manifest.json').write_text(json.dumps(record,indent=2),encoding='utf8')
