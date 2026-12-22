"""Inventory P28 evidence without fitting or reading credentials."""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import platform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    files = [p for p in HERE.iterdir() if p.is_file() and p.name != 'manifest.json']
    files += [ROOT / 'uv.lock', ROOT / 'data/train.csv',
              ROOT / 'submissions/submission9_blend_p26.csv',
              ROOT / 'research/submission9/manifest.json']
    result = dict(status='incomplete_one_outer_fold', python=platform.python_version(),
        packages={n: metadata.version(n) for n in
                  ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm')},
        outer_seed=220319, reserved_seeds_used=[], completed_outer_folds=[1],
        historical_code='run_executed.py', corrected_code='run.py',
        sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)})
    (HERE / 'manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
