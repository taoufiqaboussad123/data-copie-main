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
    mode=sys.argv[1]; record=OUT/f'wall_{mode}.json'
    if record.exists(): raise FileExistsError(record)
    if mode=='pilot': limit=420.
    else:
        p=json.loads((OUT/'wall_pilot.json').read_text(encoding='utf-8'))
        assert p['returncode']==0
        limit=2700.-p['seconds']-30.
    start=time.perf_counter()
    try:
        proc=subprocess.run([sys.executable,str(OUT/'worker.py'),mode],timeout=limit,
                            capture_output=True,text=True,encoding='utf-8',errors='replace')
        code=proc.returncode; stdout=proc.stdout; stderr=proc.stderr
    except subprocess.TimeoutExpired:
        code=-1; stdout=''; stderr='Worker stopped at hard deadline.'
    info=dict(mode=mode,seconds=time.perf_counter()-start,limit=limit,returncode=code)
    record.write_text(json.dumps(info,indent=2),encoding='utf-8')
    (OUT/f'log_{mode}.txt').write_text(stdout+'\n'+stderr,encoding='utf-8')
    print(stdout,stderr,flush=True)
    if code: raise SystemExit(code)
if __name__=='__main__': main()
