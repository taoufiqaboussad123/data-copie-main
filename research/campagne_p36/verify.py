"""Vérifie les artefacts P36 sans entraînement."""
from pathlib import Path
import hashlib, json, sys
import numpy as np

out=Path(__file__).resolve().parent
root=out.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
run=read(out/'run_info.json'); results=read(out/'results.json')
for name,digest in run['sha256'].items():
    assert sha(out/name)==digest, name
for name,digest in read(out/'audit.json')['sha256'].items():
    assert sha(root/name)==digest, name
assert sha(out/'oof_aligned.npz')==results['oof_sha256']
with np.load(out/'oof_aligned.npz',allow_pickle=False) as a:
    assert len(a['id'])==len(set(a['id']))==5000
    for j in range(1,6):
        path=out/f'fold_{j}.npz'
        assert sha(path)==results['source_sha256'][path.name]
        with np.load(path,allow_pickle=False) as b:
            ix=b['idx']
            assert np.array_equal(ix,np.flatnonzero(a['fold']==j))
            for k in ('s9','base','noM','full','blend_base','blend_noM','blend_full'):
                assert np.array_equal(a[k][ix],b[k]), (j,k)
    for k,v in results['scores'].items():
        assert abs(abs(a['y']-a[k]).mean()-v['mae'])<1e-12
manifest=out/'manifest.json'
if '--write' in sys.argv:
    files=[p for p in out.rglob('*') if p.is_file() and p!=manifest and '__pycache__' not in p.parts]
    manifest.write_text(json.dumps({str(p.relative_to(out)).replace('\\','/'):sha(p)
        for p in sorted(files)},indent=2),encoding='utf-8')
elif manifest.exists():
    for name,digest in read(manifest).items():
        assert sha(out/name)==digest, name
print('P36 vérifiée')
