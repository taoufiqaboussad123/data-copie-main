"""Reproduction bornée, avec au plus quatre workers indépendants."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parent
start=time.perf_counter(); deadline=start+1120


def run(task):
    protocol,j=task
    if (OUT/f'{protocol}_{j}.npz').exists(): return 'saved'
    remaining=deadline-time.perf_counter()
    if remaining<=0: return 'budget'
    try:
        subprocess.run([sys.executable,'-B','-m','research.campagne_p57.worker',protocol,str(j)],check=True,timeout=remaining)
        return 'saved' if (OUT/f'{protocol}_{j}.npz').exists() else 'locked'
    except subprocess.TimeoutExpired: return 'timeout'
    except subprocess.CalledProcessError: return 'error'


if __name__=='__main__':
    status={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(run,(p,j)):f'{p}_{j}' for p in ('random','group') for j in range(1,6)}
        for f in as_completed(jobs): status[jobs[f]]=f.result()
    (OUT/'reproduction_execution.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'status':status},indent=2),encoding='utf8')
