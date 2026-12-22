"""Orchestration avec plafond strict et sauvegarde des plis."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parent
VALIDATED=OUT/'validated'


def main():
    start=time.perf_counter(); deadline=start+1080; status={}
    def run(task):
        p,j=task; remaining=deadline-time.perf_counter()
        if remaining<=0: return 'budget'
        if (VALIDATED/f'{p}_{j}.npz').exists(): return 'saved'
        try:
            subprocess.run([sys.executable,'-B','-m','research.campagne_p58.worker',p,str(j)],
                           check=True,timeout=remaining)
            return 'saved'
        except subprocess.TimeoutExpired: return 'timeout'
        except subprocess.CalledProcessError: return 'error'
    for p in ('random','group'):
        with ThreadPoolExecutor(max_workers=3 if p=='group' else 2) as pool:
            jobs={pool.submit(run,(p,j)):j for j in range(1,6)}
            for f in as_completed(jobs):
                j=jobs[f]; status[f'{p}_{j}']=f.result(); print(p,j,status[f'{p}_{j}'],flush=True)
    (OUT/'execution.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'status':status,
        'worker_budget':1080,'parallel_workers':3},indent=2),encoding='utf8')


if __name__=='__main__': main()
