"""Hard wall-clock watchdog for this campaign's own worker only."""
from pathlib import Path
import json
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parent
def main():
    if len(sys.argv)!=2 or sys.argv[1] not in ('pilot','full'):
        raise SystemExit('Use execute.py pilot or full')
    mode=sys.argv[1]
    previous=list(OUT.glob('wall_pilot*.json'))
    suffix=('_'+str(len(previous)+1)) if mode=='pilot' and previous else ''
    record=OUT/f'wall_{mode}{suffix}.json'
    if record.exists(): raise FileExistsError(record)
    spent=sum(json.loads(p.read_text(encoding='utf-8'))['seconds'] for p in previous)
    if mode=='pilot': limit=min(420.,2700.-spent-30.)
    else:
        assert any(json.loads(p.read_text(encoding='utf-8'))['returncode']==0 for p in previous)
        limit=2700.-spent-30.
    if limit<=0: raise TimeoutError('P30 budget exhausted')
    start=time.perf_counter()
    try:
        proc=subprocess.run([sys.executable,str(OUT/'worker.py'),mode],timeout=limit,
                            capture_output=True,text=True,encoding='utf-8',errors='replace')
        code=proc.returncode; stdout=proc.stdout; stderr=proc.stderr
    except subprocess.TimeoutExpired:
        code=-1; stdout=''; stderr='Worker stopped at hard deadline.'
    info=dict(mode=mode,seconds=time.perf_counter()-start,limit=limit,returncode=code)
    record.write_text(json.dumps(info,indent=2),encoding='utf-8')
    (OUT/f'log_{mode}{suffix}.txt').write_text(stdout+'\n'+stderr,encoding='utf-8')
    print(stdout,stderr,flush=True)
    if code: raise SystemExit(code)
if __name__=='__main__': main()
