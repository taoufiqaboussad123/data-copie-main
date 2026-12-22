"""Inventory P30 evidence and its frozen inputs without training."""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import platform

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    files=[p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=OUT/'manifest.json']
    files += [ROOT/'uv.lock',ROOT/'data/train.csv',ROOT/'research/submission9/manifest.json',
              ROOT/'research/campagne_p29/manifest.json']
    files += [ROOT/f'research/campagne_p22/fold_{i}.npz' for i in range(1,6)]
    result=dict(status='complete_no_promotion',python=platform.python_version(),
        packages={n:metadata.version(n) for n in ('numpy','pandas','scipy','scikit-learn')},
        outer_seed=220319,reserved_seeds_used=[],
        sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)})
    (OUT/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__': main()
