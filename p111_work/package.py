from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,csv
R=Path(__file__).resolve().parents[1];D=R/'deliverables/P111';P=R/'p111_work'
files=[p for p in D.iterdir() if p.is_file() and p.name!='MANIFEST_SHA256_P111.csv']
files.extend(p for p in P.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='audit.log')
files.append(R/'deliverables/P110/p110_fresh_cdf.py')
files=sorted(files)
manifest=D/'MANIFEST_SHA256_P111.csv'
with manifest.open('w',newline='',encoding='utf8') as f:
 w=csv.writer(f);w.writerow(['path','bytes','sha256'])
 for p in files:w.writerow([p.relative_to(R).as_posix(),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()])
archive=R/'deliverables/P111_COMPLETE_RESULTS.zip'
assert not archive.exists()
with ZipFile(archive,'w',compression=ZIP_DEFLATED,compresslevel=3) as z:
 for p in files+[manifest]:z.write(p,p.relative_to(R).as_posix())
with ZipFile(archive) as z:
 assert z.testzip() is None
 for p in files+[manifest]:assert hashlib.sha256(z.read(p.relative_to(R).as_posix())).digest()==hashlib.sha256(p.read_bytes()).digest()
 print('verified archive',archive,archive.stat().st_size,len(z.namelist()),hashlib.sha256(archive.read_bytes()).hexdigest())
