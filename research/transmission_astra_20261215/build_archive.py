"""Create a local scientific snapshot without fitting or deserializing models."""
from pathlib import Path
import ast, hashlib, importlib.util, json, zipfile

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
ZIP=OUT/'archive_scientifique.zip'
MANIFEST=OUT/'manifest_archive.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def safe(p):
    rel=p.relative_to(ROOT)
    return not any(x in str(rel).lower() for x in ('8173','9029','__pycache__','.env','token','credential','secret'))
def module_file(name):
    if not name or name.split('.')[0] not in ('kit','research'): return None
    p=ROOT.joinpath(*name.split('.'))
    for f in (p.with_suffix('.py'),p/'__init__.py'):
        if f.is_file() and safe(f): return f
    return None
def source_closure(start):
    found=set(); queue=list(start)
    while queue:
        p=queue.pop()
        if p in found or not safe(p): continue
        found.add(p)
        if p.suffix!='.py': continue
        tree=ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
        package='.'.join(p.relative_to(ROOT).with_suffix('').parts[:-1])
        for node in ast.walk(tree):
            names=[]
            if isinstance(node,ast.Import): names=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):
                base=node.module or ''
                if node.level:
                    base=importlib.util.resolve_name('.'*node.level+base,package)
                names=[base]+[base+'.'+a.name for a in node.names if a.name!='*']
            for name in names:
                dep=module_file(name)
                if dep and dep not in found: queue.append(dep)
    return found
def main():
    if ZIP.exists() or MANIFEST.exists(): raise FileExistsError('Archive already exists')
    seeds=['research.submission9.prepare','research.submission8.prepare',
           'research.campagne_p25bis.analyze','research.campagne_p26.analyze',
           'research.campagne_p25.run_budget','research.campagne_p25.audit',
           'research.campagne_p25bis.run','research.campagne_p25.resume']
    # The resume module lives under p25bis.
    seeds[-1]='research.campagne_p25bis.resume'
    files=source_closure([module_file(n) for n in seeds if module_file(n)])
    explicit=[
      'pyproject.toml','uv.lock','README.md',
      'submissions/submission8_blend_AD.csv','submissions/submission9_blend_p26.csv',
      'submissions/submission7_blend_s5_s6.csv',
      'models/decote_net_submission5_20261213.joblib','models/decote_net_submission5_20261213.json',
      'models/references/kaggle_submission5_decote_net_20261214/reference_manifest.json',
      'research/HANDOVER.md','research/campagne_01/RAPPORT.md',
      'research/confirmation_p3/BILAN.md','research/campagne_p13/run_20261214_184449_bis/BILAN_BIS.md',
      'research/campagne_p16/resume.json','research/campagne_p16/plafond.csv',
      'research/transmission_astra_20261215/SYNTHESE.md',
      'research/transmission_astra_20261215/QUESTIONS_ASTRA.md',
      'research/transmission_astra_20261215/build_archive.py']
    for rel in explicit:
        p=ROOT/rel
        if not p.is_file() or not safe(p): raise FileNotFoundError(rel)
        files.add(p)
    # Preserve reports, protocols and closures as evidence, without opening reserved partitions.
    for folder in (ROOT/'research').glob('campagne_*'):
        if not folder.is_dir() or not safe(folder): continue
        for pattern in ('BILAN*.md','CLOTURE*.md','PROTOCOLE*.md','PLAN*.md','RAPPORT*.md'):
            for p in folder.glob(pattern):
                if safe(p): files.add(p)
    for folder in ('submission7','submission8','submission9','campagne_p22','campagne_p25','campagne_p25bis','campagne_p26'):
        for p in (ROOT/'research'/folder).iterdir():
            if p.is_file() and p.suffix.lower() in ('.py','.md','.json','.csv','.npz') and safe(p):
                files.add(p)
    # S9 manifest identifies the exact inputs. Verify all existing archived hashes.
    s9=json.loads((ROOT/'research/submission9/manifest.json').read_text(encoding='utf-8'))
    for name,expected in s9['sha256'].items():
        p=ROOT/name
        if not p.is_file() or sha(p)!=expected: raise AssertionError('S9 hash mismatch '+name)
        if not name.startswith('data/') and safe(p): files.add(p)
    paths=sorted(files,key=lambda p:p.relative_to(ROOT).as_posix())
    entries={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in paths}
    manifest=dict(description='Snapshot scientifique S9 et rapports historiques',
      files=entries,official_data_sha256={k:v for k,v in s9['sha256'].items() if k.startswith('data/')},
      limitations=['Les estimateurs complets S9 n’ont pas été sérialisés lors du calcul. Les recettes, paramètres et prédictions sont archivés.',
        'Les CSV officiels train/test ne sont pas copiés. Leurs empreintes permettent de vérifier les fichiers locaux.',
        'Les partitions réservées 8173 et 9029 ne sont pas utilisées.'],
      no_new_training=True)
    MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    with zipfile.ZipFile(ZIP,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths: z.write(p,p.relative_to(ROOT).as_posix())
        z.write(MANIFEST,'research/transmission_astra_20261215/manifest_archive.json')
    with zipfile.ZipFile(ZIP) as z:
        for name,info in entries.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=info['sha256']: raise AssertionError(name)
    (OUT/'archive_scientifique.zip.sha256').write_text(sha(ZIP)+'  '+ZIP.name+'\n',encoding='ascii')
    print(f'{len(paths)} fichiers vérifiés, {ZIP.stat().st_size} octets')
if __name__=='__main__': main()
