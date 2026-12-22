"""Read-only inventory for P88; writes only inventory.json beside this script."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXTS = {'.npz', '.npy', '.parquet', '.feather', '.pkl', '.joblib', '.csv'}
files = []
for p in ROOT.rglob('*'):
    if not p.is_file() or p.suffix.lower() not in EXTS:
        continue
    rel = p.relative_to(ROOT).as_posix()
    files.append({'path': rel, 'bytes': p.stat().st_size, 'suffix': p.suffix.lower()})
result = {
    'root': str(ROOT),
    'expected': {p: (ROOT / p).exists() for p in ('data/train.csv', 'data/test.csv')},
    'candidate_data_and_prediction_artifacts': sorted(files, key=lambda x: x['path']),
    'artifact_count': len(files),
    'campaign_dirs': sorted(p.name for p in (ROOT/'research').glob('campagne_p*') if p.is_dir()),
}
(OUT/'inventory.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps({k: result[k] for k in ('expected', 'artifact_count', 'campaign_dirs')}, indent=2, ensure_ascii=False))
