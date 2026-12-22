"""Téléchargement reprenable de la roue officielle autorisée pour P63-A."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
ENV=ROOT/'.venv-p63-a'
NAME='torch-2.9.1+cu128-cp312-cp312-win_amd64.whl'
URL='https://download.pytorch.org/whl/cu128/torch-2.9.1%2Bcu128-cp312-cp312-win_amd64.whl'
SHA='3a01f0b64c10a82d444d9fd06b3e8c567b1158b76b2764b8f51bfd8f535064b0'
SIZE=2862033275
CHUNK=1024**2


def main():
    if not (ENV/'Scripts/python.exe').is_file(): raise RuntimeError('Environnement isolé absent')
    parts=ENV/'wheel_parts_1m'; parts.mkdir(exist_ok=True)
    wheels=ENV/'wheels'; wheels.mkdir(exist_ok=True)
    final=wheels/NAME
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024**2),b''): h.update(b)
        return h.hexdigest()
    if final.exists() and final.stat().st_size==SIZE and digest(final)==SHA:
        print('Roue déjà vérifiée',flush=True); return
    def fetch(k):
        start=k*CHUNK; end=min(SIZE-1,start+CHUNK-1); expected=end-start+1
        dest=parts/f'{k:04d}.part'
        if dest.exists() and dest.stat().st_size==expected: return k
        for attempt in range(4):
            proc=subprocess.run(['curl.exe','--silent','--show-error','--fail','--location',
                '--max-time','180','--max-filesize',str(expected),'--range',f'{start}-{end}',
                '--output',str(dest),'--write-out','%{http_code} %{size_download}',URL],
                capture_output=True,text=True)
            if proc.returncode==0 and proc.stdout.strip()==f'206 {expected}' and dest.stat().st_size==expected:
                return k
            time.sleep(min(2**attempt,8))
        raise RuntimeError(f'Plage {k} non récupérée correctement')
    count=(SIZE+CHUNK-1)//CHUNK
    with ThreadPoolExecutor(max_workers=32) as pool:
        for n,future in enumerate(as_completed([pool.submit(fetch,k) for k in range(count)]),1):
            future.result()
            if n%100==0 or n==count: print(f'Plages {n}/{count}',flush=True)
    h=hashlib.sha256()
    with final.open('wb') as out:
        for k in range(count):
            with (parts/f'{k:04d}.part').open('rb') as f:
                for b in iter(lambda:f.read(1024**2),b''): out.write(b); h.update(b)
    if final.stat().st_size!=SIZE or h.hexdigest()!=SHA:
        raise RuntimeError('Empreinte SHA-256 incorrecte, ne pas installer')
    print('Roue officielle vérifiée SHA-256',SHA,flush=True)
    for k in range(count): (parts/f'{k:04d}.part').unlink()
    parts.rmdir()


if __name__=='__main__': main()
