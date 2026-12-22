"""Verify archived references and numerical diagnostics without fitting."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))

def main():
    old=read(ROOT/'research/transmission_astra_20261215/manifest_archive.json')['files']
    p22={p:v['sha256'] for p,v in old.items() if 'campagne_p22/fold_' in p.replace('\\','/')}
    assert len(p22)==5 and all(sha(ROOT/p)==h for p,h in p22.items())
    p28=read(ROOT/'research/campagne_p28/manifest.json')['sha256']
    assert all(sha(ROOT/p)==h for p,h in p28.items())
    s9=read(ROOT/'research/submission9/manifest.json')['sha256']
    assert all(sha(ROOT/p)==h for p,h in s9.items())
    info=[read(OUT/f'fold_{f}.json') for f in range(1,6)]
    run=read(OUT/'run_info.json')
    assert run['script_sha256']==sha(OUT/'run.py')
    assert run['model_sha256']==sha(OUT/'model.py')
    assert run['protocol_sha256']==sha(OUT/'PROTOCOLE.md')
    numerical={mode:dict(all_success=all(i[mode]['success'] for i in info),
        iterations=[i[mode]['iterations'] for i in info],
        max_final_gradient=max(i[mode]['gradient_max'] for i in info),
        max_gradient_check_error=max(i[mode]['gradient_check_max'] for i in info),
        shape_parameters_at_bound=sum(abs(v)>=4.999 for i in info for v in i[mode+'_params'][-6:]))
        for mode in ('censored','truncated')}
    result=dict(p22_verified=p22,p28_manifest_sha256=sha(ROOT/'research/campagne_p28/manifest.json'),
        p28_files_verified=len(p28),p28_status='suspendue, H1 non rejetée',
        s9_files_verified=len(s9),numerical=numerical,
        max_ridge_identity_error=max(i['identity_error'] for i in info),reserved_seeds_used=[])
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
