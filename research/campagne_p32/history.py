"""Inventory local CatBoost experiment sources, excluding caches and environments."""
from pathlib import Path
import hashlib, json, os
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
hits=[]
for base in ('kit','research','notebooks'):
    for dp,ds,fs in os.walk(ROOT/base):
        ds[:]=[x for x in ds if not x.startswith('.') and x not in ('__pycache__','catboost_info','campagne_p32')]
        for name in fs:
            p=Path(dp)/name
            if p.suffix not in ('.py','.md','.ipynb'): continue
            if p.suffix=='.ipynb':
                notebook=json.loads(p.read_text(encoding='utf-8'))
                source='\n'.join(''.join(c.get('source',[])) for c in notebook.get('cells',[]))
            else: source=p.read_text(encoding='utf-8',errors='replace')
            lines=[i for i,line in enumerate(source.splitlines(),1) if 'catboost' in line.lower()]
            if lines:
                hits.append(dict(path=p.relative_to(ROOT).as_posix(),lines=lines,
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
result=dict(scope=['kit','research','notebooks'],matches=hits)
(OUT/'history_inventory.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('\n'.join(h['path'] for h in hits))
