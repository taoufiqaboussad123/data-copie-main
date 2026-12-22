"""Align and verify the two secondary P29 OOF candidates without refitting."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
P29=ROOT/'research/campagne_p29'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    manifest=json.loads((P29/'manifest.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==h for p,h in manifest['sha256'].items())
    data={k:np.full(5000,np.nan) for k in ('s9','censored_split','truncated','mix_cs','mix_t','fold')}
    seen=np.zeros(5000,int)
    for f in range(1,6):
        with np.load(P29/f'fold_{f}.npz',allow_pickle=False) as z:
            ix=z['idx']; seen[ix]+=1
            for k in data: data[k][ix]=f if k=='fold' else z[k]
    assert np.all(seen==1) and all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(OUT/'p29_secondary_oof.npz',idx=np.arange(5000),**data)
    result=dict(status='censored_formulation_rejected_secondary_candidates_retained',
        source_manifest_sha256=sha(P29/'manifest.json'),aligned_sha256=sha(OUT/'p29_secondary_oof.npz'),
        source_files_verified=len(manifest['sha256']),rows=5000,seed=220319,
        candidates=['censored_split','truncated','mix_cs','mix_t'],reserved_seeds_used=[])
    (OUT/'archive_p29.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
