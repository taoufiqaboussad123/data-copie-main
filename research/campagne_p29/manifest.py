"""Inventory the completed P29 experiment without training."""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import platform

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    files=[p for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json']
    files += [ROOT/'uv.lock',ROOT/'data/train.csv',ROOT/'research/campagne_p22/run.py',
              ROOT/'research/campagne_p28/manifest.json',ROOT/'research/submission9/manifest.json']
    result=dict(status='complete_no_promotion',python=platform.python_version(),
        packages={n:metadata.version(n) for n in ('numpy','pandas','scipy','scikit-learn','lightgbm')},
        outer_seed=220319,reserved_seeds_used=[],sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)})
    (OUT/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__': main()
