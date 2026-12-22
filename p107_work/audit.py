"""Read-only audit of the extracted research archive and official inputs."""
import csv, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

rows=[]
with (ROOT/'MANIFEST_SHA256_P97_P106.csv').open(encoding='utf-8-sig',newline='') as f:
    for r in csv.DictReader(f):
        p=(ROOT/r['path']).resolve()
        assert p.is_relative_to(ROOT)
        actual=sha(p) if p.is_file() else None
        size=p.stat().st_size if p.is_file() else None
        rows.append({**r,'actual_bytes':size,'actual_sha256':actual,'status':'ok' if actual==r['sha256'] and size==int(r['bytes']) else ('missing' if actual is None else 'mismatch')})
with (OUT/'manifest_audit.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
files={}
for rel in ['data/train.csv','data/test.csv','data/sample_submission.csv']:
    p=ROOT/rel;files[rel]={'exists':p.is_file(),'sha256':sha(p) if p.is_file() else None}
arcdir=ROOT/'research/campagne_p83_quater_reprise'
checks=json.loads((arcdir/'verifications.json').read_text(encoding='utf8'))['sha256']
for seed in (84471613,84471614):
    for fold in range(1,6):
        for rel in (f'research/campagne_p83_quater_reprise/fold_{seed}_{fold}.npz',f'p103_work/graph_features_{seed}_{fold}.npz'):
            p=ROOT/rel;files[rel]={'exists':p.is_file(),'sha256':sha(p) if p.is_file() else None}
            if p.parent==arcdir: files[rel]['historical_hash_pass']=files[rel]['sha256']==checks[p.name]
sources={}
for rel,expected in json.loads((arcdir/'integrite.json').read_text(encoding='utf8'))['original_hashes'].items():
    p=ROOT/rel;sources[rel]={'exists':p.is_file(),'expected':expected,'actual':sha(p) if p.is_file() else None}
    sources[rel]['pass']=sources[rel]['actual']==expected
for m, rel in [('research/campagne_p22/run_info.json','research/campagne_p22/run.py'),('research/campagne_p28/manifest.json','research/campagne_p28/run_executed.py')]:
    j=json.loads((ROOT/m).read_text(encoding='utf8'));expected=j.get('script_sha256') or j['sha256'][rel];actual=sha(ROOT/rel)
    sources[rel]={'exists':True,'expected':expected,'actual':actual,'pass':actual==expected}
report={'manifest_rows':len(rows),'manifest_ok':sum(r['status']=='ok' for r in rows),'manifest_issues':[r for r in rows if r['status']!='ok'],'official_and_caches':files,'historical_sources':sources}
(OUT/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print('manifest verified',report['manifest_ok'],'of',len(rows),'issues',len(report['manifest_issues']))
for r in report['manifest_issues']:print(r['status'],r['path'])
print('official and caches',sum(x['exists'] for x in files.values()),'of',len(files),'P83 hashes',sum(x.get('historical_hash_pass',False) for x in files.values()))
print('historical sources', [(k,v['pass']) for k,v in sources.items()])
